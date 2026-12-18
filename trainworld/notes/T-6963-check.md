VERDICT: simplest
- Packing already runs off the main thread in the sums worker (`inSums` in [demandQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandQueries.ts#L1283-L1310)); what remains on the main thread is `unpackDays` plus updating `this.days` / Preact signals ([demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L104-L110), [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L179-L216)).
- One `MessageChannel` yield at the end of `daysOf` (moving `yieldNow` out of worker-side [demandWorkerState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerState.ts#L626-L632) into a leaf module and re-exporting it) is the smallest change that splits the two halves across tasks without duplicating the helper. Nothing is derived and repaired.

2. edit time ok
- The build adds one `MessageChannel` task per demand publish (not inside any loop over stops, pairs, or lines, and not on edits/trials/previews), and avoids timers/`requestAnimationFrame` so hidden tabs are not throttled ([architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L485-L486)).

3. derived state: none
- `yieldNow` is stateless and `daysOf` already returns a fresh `DayDemand[]` after an `await` ([demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L192-L216)).

4. visible: as asked
- The build is the yield only: no new UI, text, or behavior change; trip figures arrive one event-loop turn later and the long frame splits into two. The camera gate (which would delay figure updates up to ~2 s while panning) is held under "Not asked for" for Anita's word ([T-6963-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6963-plan.md#L85-L88)).

4b. limits: ok
- The stop rule compares tree vs. master in the same `bench_hold` run on `asianita-day633.save` ("no worse than master's in that run", at least 2x worse goes to Anita). The "under about 50 ms" check comes directly from the task's Goal ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L296)) and only decides whether `T-6963` closes or stays open with `finish --left` ([T-6963-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6963-plan.md#L114-L120)). No penalty, rule, or test limit is removed.

5. gaps: none
- Independent `git grep` matches every reader in the plan's table: all 12 `daysOf` call sites ([demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L233), `:278`, `:362`, `:401`, `:523`, `:570`, `:632`, `:634`; [demandAside.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandAside.ts#L310), `:930`, `:934`, `:965`), all 10 `inOrder` call sites, all `yieldNow` imports/calls ([demandWorkerState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerState.ts#L626), `demandWorkerTools.ts`, `demandWorkerSolve.ts`), all `cameraMoving` readers ([today.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/today.ts#L355), [overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L166-L170)), and all `this.days` / `.pub.days` assignments outside `daysOf` ([demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L744), `demandAside.ts`, `demandClientCache.ts`).
- Done command (`npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`, plus the single-run master-vs-tree probe on real save `asianita-day633.save`) is complete; no new off-by-default setting, no edit pricing/charging paths touched, and re-exporting `yieldNow` keeps all worker callers unbroken.

6. goal P1 still untrue: a whole-save demand publish still scales with save size (the yield only splits unpack and signal-apply into two tasks, and may leave either half over 50 ms), and other edit-wait work remains; held by T-6963 (if left open) and T-6959 (among other `{goal:P1}` tasks in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L290-L297)).
goals: none further away
- The build adds no refusal, rollback, or undo (Track 4, Track 9 untouched), touches no track/line/demand rules, and adds only one `MessageChannel` yield per publish (not a step-sized slowdown on any Performance goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L32-L36)).

CHECK: PASS
