VERDICT: simplest
Moving the four non-drawn publish subscribers (`clockFeeds`, `demandFeed`, `achievements.demandFigures`, `editNote`) behind one `laterTask` helper in [yieldNow.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/yieldNow.ts) and yielding before each [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L174-L176) `inOrder` job is the simplest way to break up the apply frame without changing when figures reach the map.

2. edit time ok
No whole-world scan is added; the same per-publish work runs in separate tasks, and map/money updates stay in the apply task.

3. derived state: `demandFigures` ([achievements.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/achievements.ts#L419-L430)) changes from a `computed` to a `signal` written asynchronously via `laterTask`, so it must be cleared synchronously to `null` (and its queued task cancelled) whenever its guard fails or `gameStamp` changes.

4. visible: as asked
No new UI, text, or changelog; shorter pan hitches and achievement updates at most one task later.

4b. limits: ok
The regression gate compares worst frame and `>50 ms` frames against master in the same run; the ~50 ms threshold only decides close vs. `finish --left` (matching [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L296)). No penalty, rule, or test limit is removed, and 0 track rule rows are added or rewritten.

5. gaps: two cancellation/ordering fixes needed before build (readers table, done command, and T-6999 compatibility otherwise match master):
- **`fed.value` in `demandFeed.ts` must stay synchronous in the effect:** Moving `fed.value = { game, seq }` ([demandFeed.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demandFeed.ts#L62-L82)) into `laterTask` leaves `moneyCaughtUp` ([demandFeed.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demandFeed.ts#L34-L37)) `true` during the gap after a publish settles, letting `scoreSettled` ([points.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/points.ts#L110-L129)) and `account.ts` ([account.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts#L471)) read stale `workedPoints`. Keep `seq` and `fed.value = { game, seq }` synchronous in the effect; defer only the diff, `railTripsByRegion`, `stars`, and `post`.
- **Cancel queued `laterTask` on early returns / state resets (same-game races):** `gameStamp` alone does not catch in-game invalidations when an effect returns early without re-scheduling `laterTask`:
  - [editNote.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/editNote.ts#L163-L184) / [editNote.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/editNote.ts#L200-L241): if a new edit (`editStamp`), `w === null`, `kind !== day`, or `updating`/`loading`/`held` happens before a queued settle `laterTask` runs, the stale task will overwrite `base` and call `setPending(null)`, dropping the new edit's note (note also `editNote.ts` does not currently import `gameStamp`).
  - [achievements.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/achievements.ts#L419-L430): if `!w || !net || !v || marketWaiting(d)` becomes true (e.g. an edit starts) before `laterTask` runs, clear `demandFigures.value = null` synchronously and cancel the queued task so stale figures aren't written back.
  - [demandFeed.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demandFeed.ts#L102) (`forget`) runs *before* `gameStamp` moves (`demandFeed.ts:43`), so cancel any queued `demandFeed` task in `forget` (and similarly in `clockFeeds.ts` `forgetSent`). Supporting `laterTask(key, null)` (or a `cancelLaterTask(key)` helper) fixes all four cleanly.
- **T-6999 status:** [LinesTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx#L501-L533) has already landed on master with no shared files; the plan's note to wait for T-6999 before the timing check is already satisfied.

6. goal P1 still untrue: this splits demand-publish frame work into separate tasks on big saves rather than making edit wait independent of save size; held by T-6959, T-6972 and other P1 tasks.
goals: none further away

CHECK: PASS WITH FIXES
