VERDICT: simplest

1. **Simpler model:** No simpler model exists. Moving `stepBoarding()` out of `riders` and `transfers` onto the existing `boardingTimer` (extracting the 2-line timer reset already in [clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L194-L195)) and stepping 1 line per call inside `stepBoardingNow`'s existing 8 ms loop ([clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L75-L76)) keeps one model, touches no Rust, and adds no fallback or parallel path.
   rule: Clicking to edit while new riders are being loaded waits for at most one line's train loads, and loads and platform crowds follow a few tens of milliseconds later; exceptions: an edit's own service loads still step 3 lines before its state (`editSteps`) so a service edit keeps its own loads with its state (keep).

2. **edit time ok**
   - Directly removes the multi-line synchronous `riders` wait ahead of clicks ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1104), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1115)).
   - On a big save with hundreds of lines, `stepBoardingNow` still runs in `STEP_SLICE_MS = 8` ms slices ([clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L48), [clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L75-L76)), and `Boarding::ensure_where` resumes from `self.cursor` in O(1) amortized work per line ([boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L840-L869)); calling `boarding_step(1)` instead of `boarding_step(3)` only adds ~1 extra `Self::key` hash and `vec![None; nl]` per line (microseconds), so big-save throughput stays essentially unchanged.

3. **derived state: none**
   - Reuses the existing `boardingTimer` and `Boarding` accounts; adds no cache, copy, or refresh point.

4. **visible: as asked**
   - No new UI or player text. `tools/diag_report.mjs` is a developer CLI script.

5. **limits: ok**
   - No fixed speed/memory stop rule, no removed penalty/rule/test limit, and no track-rule changes.

6. **gaps: minor plan-bookkeeping fixes (no code/correctness gaps found)**
   - **Readers after `riders` / `transfers`:** Checked all callers and readers; none break, and figures come out identical (no Rust change):
     - *Today's figures* ([clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L402-L415)): `today()` already returns `todayState.todayLast` while `boarding_step(0)` is true. On a first load (`todayLast === null`, [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L354)), a `today` query arriving in the brief gap before `boardingTimer` fires returns empty (same as master already does for any save with >3 lines), then `stepBoardingNow` bumps `todayState.todayGen++` ([clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L70)) and `sendTrips(true)` triggers `accountVersion.value++` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1389)), which re-queries `today`, `LinesTab`, `StationsTab`, `TroubleList`, `CrowdingPanel`, `TrainInspector`, `schedule.tsx`, and `stretchLoad.ts`.
     - *Crowding & full trains* ([clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L78-L82), [boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L978-L984)): `boarding_hour_kept` already leaves rider-stale lines on their last loads until `stepBoarding` finishes and sends `sendTrips(true)`. Because `riders` still sets the timer even when cleared, `sendTrips(true)` still goes out when away-day riders are cleared.
     - *Money by the hour* ([clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L285-L370), [clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L504-L536)): `settle()` reads fares from `cs.lineIncome` (`demandFeed`), not `boarding`; `boarding` only feeds `shapeHour` (intra-hour timing), and `settle()` always pays `wf = 1` by hour end.
     - *Save written meanwhile*: `Boarding` is not saved ([track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L3453)).
     - *Tests & callers*: `stepBoarding` is only called from [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1104), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1115), and internal timers in `clockDemand.ts` (can become non-exported once `scheduleBoarding` is exported). No existing test in `checks/` or `app/src/` calls `stepBoarding` or assumes synchronous load computation inside `riders`.
   - **Backlog, 60x speed, big saves, and timer starvation:**
     - *No backlog growth:* `set_riders_day` overwrites `self.riders[day]` in place ([boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L571-L604)); superseded demand results are dropped instead of queued.
     - *60x speed & big saves:* At 60x (1 game hour/wall s, [clock.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/clock.ts#L17-L22)), `turnHour()` already sends `withBoard = false` while `accountStale()` is true ([clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L186)) — unchanged from master. On fast-line big saves, the 8 ms slice still completes ~8 ms of lines per timer task; on slow-line saves (10–40 ms/line), yielding after 1 line adds ~4 ms nested-timer gap per line (~84 ms over 21 accounts) while cutting click queue wait from up to 1.2 s to 10–40 ms.
     - *Timer starvation:* Preview rests are capped at `BOARD_HOLD_MS = 3000` ms ([clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L62-L69)), after which `boardHeldAt = -1` forces completion. `riders` arrives in finite bursts of 3 per demand stage ([clockFeeds.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/clockFeeds.ts#L35-L52)), not a continuous 0 ms stream, so `boardingTimer` cannot be starved.
   - **Master claims verified:** All cited files and line numbers match master ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1097-L1117), [clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L42-L89), [clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L192-L197), [boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L571), [clockFeeds.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/clockFeeds.ts#L30-L53), [architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L131), [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L3462), [diag_report.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/diag_report.mjs#L207)).
   - **Fixes to add to the plan/brief before launch:**
     1. Clarify scope of `tools/diag_report.mjs`: line 3 says "Section 4 is the fix; build that and nothing more", while `diag_report.mjs` is mentioned at line 116 and listed in `## Production files` (line 130).
     2. Add the **App logic** verification line (typecheck + 1 game run on the typical save or Macau save confirming clicks right after `riders` wait for at most 1 line and loads match, plus the fallback "if it doesn't reproduce in 2 runs, stop and report the shape you need").

## Goals

- No goal tag on the proposed task (`T-8501` is not yet in `TASKS.md`).
- goals: none further away

CHECK: PASS WITH FIXES
