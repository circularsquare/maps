1. VERDICT: simplest
   - Reuses the existing `retryPlan` ladder ([oomRetry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oomRetry.ts#L28-L41)), the existing `mark.workers` field in `tw-load-started` ([loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L368), [loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L413-L417)), and T-7628's `noTrips` / `TopBar` / `calculateTrips` path ([main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L237), [TopBar.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TopBar.tsx#L316-L333), [clockSaves.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaves.ts#L200-L208)), while deleting `diedUnopened` and the "once only" rule with no old path kept beside it.
   - Stress-test checks against master:
     - **Death vs close / background eviction:** `pagehide` clears `tw-load-started` ([loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L519)), and `visibilitychange` sets `mark.hidden = true` ([loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L521-L528)), which `lastLoadDied()` and `retryDiedLoad()` reopen normally with trips ([loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L456-L460), [oomRetry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oomRetry.ts#L49)).
     - **No reopen loop when no-trips dies:** `startLoad` calls `startGameWait` then synchronously `startWithoutTrips()` ([main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L235-L237)); `noteLoadWorkers(0)` records `workers: 0` immediately, and with `lastLoadDied()` accepting `>= 0` ([loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L476)), `d.workers ?? poolSize()` evaluates to `0`, stopping at the out-of-memory screen.
     - **Loss since last save:** unchanged from today (at most edits since the last autosave, which runs on paid construction and `AUTOSAVE_MS`, [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L536-L537), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L849)).
     - **Computer after two deaths:** if a retry dies while loading (`d.retry` set), `retryPlan` returns `{ kind: "trips" }` instead of the OOM screen, capping consecutive deaths at two; if the retry finishes loading, `markPlaying()` clears `retry` ([loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L494-L499)) so later play deaths step down the ladder normally.
     - **Way back (`Calculate trips` dying again):** `calculateTrips()` saves and navigates to `?slot=<key>` ([clockSaves.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaves.ts#L207)), firing `pagehide` to clear the old mark and opening with trips; if that dies again, `workers` is `1` (or `undefined` -> `poolSize() === 1`) and `retry` is unset, so it returns to no-trips cleanly. `tw-died-slot` stays set while `tripsOff` is true ([loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L533)), so opening later from the start menu still warns.
   - rule: When a saved game runs out of memory, it opens again lighter — fewer cores, no intercity trips, less detail, then without trips — and only shows the out-of-memory screen if it dies even without trips; exceptions: a game not yet in a slot (keep: nowhere to reload into) and a URL with `?demandWorkers` fixed (keep: debug override cannot lower workers).

2. edit time ok
   - Only runs at page startup ([main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L207-L240)) and load failure ([oomRetry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oomRetry.ts#L103-L119)); nothing touches edits, trials, or previews.

3. derived state: none
   - Stores `0` in the existing `mark.workers` field of `tw-load-started` once in `startWithoutTrips()`; nothing to keep in sync after edits.

4. visible: as asked (pending Anita's yes on the task itself, since it reverses her 11-23 answer; note that the plan's `Ask Anita` text only mentions a phone, whereas the unified rule also opens without trips on a computer after two deaths and drops "Play without intercity trips" from the died-tab OOM screen — worth adding one clause to the ask).

5. limits: ok
   - No fixed speed or memory stop rule, no penalty or test limit removed, and 0 track rule rows added or rewritten.

6. gaps: minor fixes only:
   - Deleting `diedUnopened` leaves `gameLoadSeq` unused in [oomRetry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oomRetry.ts#L14); remove that import too.
   - In `retryPlan` ([oomRetry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oomRetry.ts#L28-L41)), check `ran === 0` before `if (d.retry)` so a 0-worker load can never return `{ kind: "trips" }`.
   - In [oomRetry.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oomRetry.test.ts#L89), case 3 also asserts `"while playing"` (list it alongside cases 6 and 9 under changed expected results), and `dies()` at [oomRetry.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oomRetry.test.ts#L111) only returns `slot`, so cases 6 and 9 need to check `noTrips` as well.
   - All readers of `retryPlan`, `diedLoad`, `noteLoadWorkers`, `startWithoutTrips`, `diedUnopened`, `withoutIntercityUrl`, and `diedLoadReport` match master. All commands in [T-7717-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7717-plan.md#L97) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L211) (`ts_test_form`, `npm run check`, `checks_scripts`), and the verification matches the "App logic" budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L115) using `checks/player-saves.json`'s `typical` save.

## Goals
- No `GOALS.md` goal id in T-7717's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L591)).
- goals: none further away

CHECK: PASS WITH FIXES
