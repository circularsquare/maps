VERDICT: simplest

1. **Simplest model & player rule:**
   The two-question split (`cityBubbles.ts` asking only the helper worker for the first drawing, while the full answer runs in parallel and Landing 2 serves the kept last final from solving workers) is the simplest model that covers S1–S3 without reverting T-3493's memory savings; it deletes the old fixup machinery (`unreadable`, `markUnreadable`, `bubblesBare`, `bareForBubbles`, bubble half of `bareFirst` in Landing 1; `gone`, `lastLegs`, `lastReg`, `lastAir`, `addLastAir`, and optionally `keepShownSums` in Landing 2).
   rule: When you view a city, its demand bubbles appear within seconds—even while trips are calculating—in a neutral colour without train share if your lines reach it and the full answer isn't ready yet, then update with train share and trips with other places when ready; exceptions:
   - Phone/tablet (`phoneLoad`, `auxShared`, [demand-runtime.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-runtime.md#L211-L215)): one worker is both solving and helper, so first drawing waits for its next break — **keep** (saves 65–80 MB on small devices).
   - Slow/failed download (10/30/60 s retry) — **keep** (network reality).
   - Kept result after opening a save or after a worker restart (Landing 2): no last final in the solving worker, so train share waits for the final while neutral bubbles still draw within seconds — **keep** (unavoidable without keeping solve state across loads/restarts).
   - Game still loading (loading card covers the map) — **keep** (player is on the loading card). (WRONG, 12-26, T-7914: the map is in view and in use around the card, so this exception goes on computers.)
   - Bubble sizes grow slightly when the full answer adds trips with other places (~5.5% in Nanjing) — **keep** (unavoidable if the first drawing never waits on a solving worker).

2. edit time ok
   Touches only demand bubble queries, `commuterView.ts`, and (in Landing 2) demand worker query handlers; no track edit, preview, trial, or whole-world scan is added.

3. derived state: none
   Replaces existing derived/fixup state (`unreadable`, `lastReg`, `lastAir`, `keepShownSums`). The only new bookkeeping is `cityBubbles.ts` telling `sweep` ([demandClientPacks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPacks.ts#L535-L570)) which drawn cities still await a full answer so their bare copy isn't closed early, and pinning the shown version in `versions`/`auxJobs` ([demandWorkerPlan.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerPlan.ts#L540), [demand.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demand.worker.ts#L109-L110)) until a newer final replaces it.

4. visible: as asked (pending her yes to open ask `a-2026-12-23-30` in [asks.json](file:///C:/Users/anita/projects/maps/trainworld/notes/asks.json#L5))
   Neutral colour, hidden mode bar, `totals: null` on click, and hover line `"Train share still calculating"` represent the missing train share that `a-2026-12-23-30` asks about; the plan already defines the fallback if she says no, and lists the one new string for post-landing text review.

5. limits: stop rule in section 3 ([T-7552-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7552-plan.md#L70-L71)) uses a fixed memory cap (`150 MB` helper growth) and compares against old note figures (`353 MB` from T-4501, `657 MB` from T-3493) instead of comparing against master's figures in the same run.
   No penalty, rule, test limit, or track refusal is removed or loosened; no track rule rows are added.

6. gaps:
   - **Banned save in section 3:** [T-7552-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7552-plan.md#L70) measures on `t1156-all-china.save`, which Anita banned for measurements in [DECISIONS.md](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L792) ("never t1156-all-china.save ('kinda a scam')"). Measure on her Asia save (`artifacts/trainworld/perfbench/saves/asianita-day568.save` or `asianita-day633.save`) and/or `T-007-real-nyc.save` instead.
   - **Missing caller in Landing 1 file list:** Landing 1 deletes `bareForBubbles`, which is called at [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L343), but `demandClientPublish.ts` is omitted from Landing 1's Production files ([T-7552-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7552-plan.md#L188-L198)).
   - **Test command not allowlisted as written:** Section 5 ([T-7552-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7552-plan.md#L107)) says "run with `vite-node`"; [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L205-L208) requires `npm run test:ts --prefix trainworld/app src/game/cityBubbles.test.ts`.
   - **Budget & benchmark ownership:** Section 3 + Landing 1 Done when ([T-7552-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7552-plan.md#L70), [L159-L160](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7552-plan.md#L159-L160)) ask the worker for multiple save runs plus a `perf_bench` run. Per [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L186-L195), fold the helper-memory read into the single Asia game run, and have the worker request the NYC `perf_bench` run from the orchestrator (Helium worker under `bench_hold.ps1`).
   - **Minor details to fix before launch:**
     - `attachPurp` in [commuterView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/commuterView.ts#L601-L650) calls `cellModes(...)` for 4 purposes when colour-by-purpose is on; ensure it skips `first` drawings so neutral colour holds under every colour scheme and no solving-worker query fires.
     - Name the exact i18n files in Landing 1 ([en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json) and [context.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/context.json)), and note the changelog area (e.g. `demand --fix`).
     - [DECISIONS.md](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L578-L609) line numbers in section 7 ([T-7552-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7552-plan.md#L128)) are off by 1: L578 (T-3493), L582 (T-4501), L609 (T-4265).

## Goals

- Head tag goals: none on T-7552 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L111).
- goals: none further away (all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) checked; moves P3 closer).

CHECK: PASS WITH FIXES
