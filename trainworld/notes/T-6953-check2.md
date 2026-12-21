### Status of `T-6953-plan.md` against master today

- **Already done:** **All** of [T-6953-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6953-plan.md) has already landed on master (and its paired run is recorded in [T-6953.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6953.md#L33-L87)):
  - `tripsByLine(trips)` WeakMap CSR index in [profiles.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/profiles.ts#L43-L60).
  - `TrainIndex.syncTrips` and its `lineOff`/`lineTrips`/`trips`/`tripCount` fields removed; `TrainIndex.query` calls `tripsByLine(trips)` ([trainCull.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainCull.ts#L105-L174), [trainCull.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainCull.ts#L244)).
  - `TrainGuard` selective visits (`steadyTime`, `frame`, `visited`, `visits`, `visitCount`, `active` at [trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L126-L131); `hasState` and `visit` history helper at [:648-665](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L648-L665); `remap` carrying `visited` and rebuilding `active` at [:668-722](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L668-L722); `draw` rebuilding `active` at [:747-752](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L747-L752); clock-jump clearing `steadyTime`/`active`/`gapped` at [:774-786](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L774-L786); up-front `seen` pass + sorted `visits` loop at [:797-861](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L797-L861); carried-lag and `dropTrain` calling `visit` at [:1004](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L1004) and [:1118](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L1118); `clampHolds` and `steady` looping over `visits` at [:1024-1025](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L1024-L1025) and [:1051-1089](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L1051-L1089)).
- **Claims about master that no longer hold:**
  - [T-6953-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6953-plan.md#L11-L20) claims `update`, `clampHolds`, and `steady` run three whole-buffer loops over every trip per frame; all three already iterate `this.visits[0..this.visitCount)` on master.
  - [T-6953-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6953-plan.md#L45-L68) and [:83-86](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6953-plan.md#L83-L86) list changes and deletes (`tripsByLine`, `TrainIndex.syncTrips`, lazy `seen === 2`) that are already done on master.
  - [T-6953-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6953-plan.md#L70-L79) cites pre-landing line numbers in `trainCull.ts` and `trainGuard.ts` from master `4f5bbfa19`.
  - [T-6953-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6953-plan.md#L155-L157) targets ~0.5 ms off 1.6 ms on dense ground; master is already at ~1.1 ms ([T-6953.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6953.md#L82-L83), [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L143)).
- **Can the part that is left start as written?** **No.** Nothing in [T-6953-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6953-plan.md) remains unlanded. What is left of T-6953 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L142-L144) (the remaining ~1.1 ms/frame on dense ground: per-frame candidate allocations in `holdOnSingles`/`holdAtConflicts`/`holdForPlaces`, whole-buffer `remap`, and line checks) has **no plan**—in fact [T-6953-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6953-plan.md#L94) and [:156-157](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6953-plan.md#L156-L157) explicitly deferred it. (Also note [T-6946.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6946.md#L43) found `NetworkRenderer.draw` owns no >50 ms frame on the 12-21 production build, averaging 0.6 ms/frame over the pan, so the orchestrator should decide under [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L120) whether to write a new plan for the remaining ~0.56 ms or close T-6953.)

---

### Plan check

VERDICT: simplest
The selective-visits design itself (already landed) is the simplest model for avoiding whole-buffer per-frame scans; no old model was kept beside it (`TrainIndex.syncTrips` was deleted).

2. edit time ok
`TrainGuard` runs only on rendered frames, not on edits, trials, or previews, and `tripsByLine` replaced `TrainIndex.syncTrips`.

3. derived state: active list, per-trip visit stamp, `steadyTime` on `TrainGuard` ([trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L126-L131)), and `tripsByLine` WeakMap ([profiles.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/profiles.ts#L43-L60))
All four are already implemented on master with the refresh/reset points named in [T-6953-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6953-plan.md#L100-L115).

4. visible: as asked
No player-visible change, new UI, or player text.

5. limits: ok
Both stop rules compare the tree against master in the same run ([T-6953-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6953-plan.md#L135-L139)); no fixed speed/memory threshold and no track rule or test limit touched.

6. gaps: plan is obsolete (already landed) and does not cover the remaining work in `TASKS.md`
- Every code edit, deletion, and test in [T-6953-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6953-plan.md#L45-L86) is already on master (verified in [profiles.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/profiles.ts#L43-L60), [trainCull.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainCull.ts#L105-L244), [trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L126-L1132)).
- The remaining task in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L142-L144) (dense-ground single-track candidate allocations, whole-buffer `remap`, line checks) is unplanned and needs either a new plan or closure.

### Goals

goal P1 still untrue: [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L35) ("The wait after an edit grows with what the edit touches, not with the size of the save.") is about edit waits, whereas T-6953 only optimizes per-frame guard drawing (and this plan is already landed); held by T-7227, T-7228, T-7229, T-7231, T-7236 and other open P1 tasks ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L153-L170)).

goals: none further away
No refusal, rollback, or regression to any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md).

CHECK: FAIL
