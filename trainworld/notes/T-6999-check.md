VERDICT: simplest
1. Deferring hover text to `LazyTip` and caching the non-hourly inputs (`scopedLists`, per-line cities/modes, filtered+sorted order, lazy `figure(l)`) is the simplest model for one landing, since rider figures really change every game hour. Holding viewport-only row updates for the timing check is appropriate.

2. edit time ok
Nothing in [tip.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/tip.ts), [LinesTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx), [listScope.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/listScope.ts), or [StationsTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StationsTab.tsx) runs on sim edits, previews, or trials (provided `figure(l)` keeps `untracked`, see gaps).

3. derived state: none
The three caches are pure input-keyed memoization rebuilt when inputs change, with no post-edit repair (once the missing cache keys in item 5 are included).

4. visible: as asked
No player-facing text, layout, or behaviour changes; hover text is identical and refreshes via `MutationObserver` ([tip.ts:265](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/tip.ts#L265)) while hovered.

4b. limits: fixed 50 ms stop rule on `lines-hour` (a) and close/left split
[T-6999-plan.md:118-123](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6999-plan.md#L118-L123) checks `lines-hour` (a) against a fixed `50 ms` ceiling ("has no Lines tab frame over 50 ms") and uses fixed `50 ms` to decide close vs `finish --left`, instead of comparing with master in the same run (only (b)'s pass rule "at most half master's" and Leeds/St Petersburg compare with master). Express (a)'s pass rule against master in the same run too. No penalty, rule, or test limit is removed.

5. gaps: four implementation gaps (readers table verified: `scopedLists`, `crowdLevel`, `lineMoneyTip`, `dayNote`, `data-tip`, `twListStats`, and `trainworld/checks` all match)
- **Order cache key will always miss and omits filter/sort inputs:** `groupTree(listed)` ([lineGroups.ts:29](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineGroups.ts#L29)) allocates a new `Map` every render, so keying on `tree` by identity defeats the cache; it depends on `w.save.lines` and pending panel fields ([pending.ts:578-580](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pending.ts#L578-L580)). Filtering before sorting also makes the cached `items` depend on `q` (`linesFind.value`), `view.modes`/`view.cities`, `sel` (`isSel`), `w.lineStats` (`passes`, `kind` sort), and `cityOf`/`zonesLoaded` (`city` sort) ([LinesTab.tsx:382-452](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx#L382-L452)). Removing `sorted` also requires updating the empty-state check at [LinesTab.tsx:704](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx#L704) and `findGroup` callers ([LinesTab.tsx:459,517,685](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx#L459)).
- **Lazy `figure(l)` must stay inside `untracked(...)`:** `figuresOf` calls `trainsNowAt` (reads `world.value`, [lineRunning.ts:20](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineRunning.ts#L20)) and `runningToday` (reads `moneyState.value`, [today.ts:223](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/today.ts#L223)). Dropping `untracked` from [LinesTab.tsx:349](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx#L349) would re-subscribe `LinesTab` to `world.value` and re-render it on every track/blueprint edit.
- **Missing cache keys:** `modeChoices` ([LinesTab.tsx:376-377](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx#L376-L377)) reads `w.lineStats[l.id]`, so include `w.lineStats` in the city/mode cache key. `scopedLists` ([listScope.ts:81-82](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/listScope.ts#L81-L82)) reads `busStopsById(w)` from `world.peek()`, so include `busStopsById(w)` in its cache key.
- **`.ts` file for JSX component:** [tip.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/tip.ts) is `.ts`, not `.tsx`; `LazyTip` must use `h(...)` from `"preact"` or live in a `.tsx` file.

6. goal P1 still untrue: this removes hourly/pan Lines tab re-render cost rather than making edit waits independent of save size; held by T-6558, T-6560, T-6565, T-6566, T-6567, T-6934, T-6938, T-6946, T-6948, T-6953, T-6959, T-6963, T-6972 ([TASKS.md:216-305](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L216-L305)).
goals: none further away

CHECK: PASS WITH FIXES
