VERDICT: simplest
1. One `lineMarks.ts` module avoids an import cycle between `LineInspector.tsx` and `MareyChart.tsx` while removing the duplicate decoder (`flatsFrom`/`Flat`), and one `ScheduleCells` with a `weekend` flag folds the shared layout/hovers/limits of `LevelCells` (`schedule.tsx:139-203`) and `WeekendCells` (`schedule.tsx:211-264`) while leaving the distinct edit helpers in `game/world.ts`. Leaving the stop-removal guard to T-7783 avoids rewriting it twice; `TASKS.md:800` already reflects this.
   rule: Each line's at-grade marks are decoded and formatted in one place, and weekday and weekend timetable cells share one layout told which day it is; exceptions: none (existing weekday vs weekend behaviours stay as today).

2. edit time ok
   No new queries, loops, or per-edit work. `MareyChart` will now call `nearestStation` for the few marks with `n === 0` that it filters out (`MareyChart.tsx:108-117`, `200`), which runs only when the chart's `lineMarks` query answers.

3. derived state: none
   Pure UI consolidation; no cache, table, or copy that needs refreshing after edits.

4. visible: as asked
   Two tiny consistency fixes from collapsing the copies:
   - Chart mark hovers with 2+ other lines switch from `tList` ("A, B and C", `MareyChart.tsx:112`) to `tSeries` ("A, B, C", `LineInspector.tsx:195`), matching `i18n/context.json:1415-1416` ("their names joined by commas").
   - Weekend stepper buy/free hovers during an in-flight weekday headway edit will count the pending weekday trains (`autoPending`, `schedule.tsx:146-149`) instead of the old settled ones (`rowTrainsShown` in `schedule.tsx:213`).

5. limits: ok
   No fixed speed/memory stop rules, no penalties/rules/test limits removed, and no track rule rows added or rewritten.

6. gaps: none
   - **Readers & deletes verified**: `lineMarks` has only `LineInspector.tsx:626` and `MareyChart.tsx:200`; `LevelCells` (`schedule.tsx:410, 480`) and `WeekendCells` (`schedule.tsx:480`) have no other callers; `<Schedule period>` has only `BusInspector.tsx:563`, `LineInspector.tsx:986`, `SchedulePanel.tsx:332, 356` (`BusInspector.tsx:15` is the only caller whose `periodAt` import becomes unused; `LineInspector.tsx:618` and `SchedulePanel.tsx:124` still use `periodAt`); `manyOf` (`schedule.tsx:51`) has zero callers; `schedule.many` stays in the i18n files to avoid churn. Note for the worker: removing `flatsFrom` also leaves `tList` (`MareyChart.tsx:14`) and `nearestStation` (`MareyChart.tsx:16`) unused in `MareyChart.tsx`.
   - **Every difference between copies checked**:
     - *Props, keyboard steps, disabled states, buses/ferries, exact stops*: Both count steppers pass `jump`, both headway steppers pass `wide jump jumpUnit`, neither uses `disabled` (both shake on `false`), buses/ferries go through `<Schedule>` with default `NO_LIMITS`/`caps = []` and `onRails(v) === false` (`BusInspector.tsx:563`, `SchedulePanel.tsx:356`), and exact daily lines return early in `Schedule` (`schedule.tsx:362-369`) or render `<ExactControls>` (`SchedulePanel.tsx:330`). No CSS selector under `table.sched` picks direct `td >` children (`style-inspector.css:38-70`, `style-screens.css:41`, `style.css:380`), so wrapping both in the shake `<span>` is safe.
     - *Price hovers & clamps*: All differences are accounted for — table 2 covers `busyTip`, `refusedRaise`, `data-guide`, plus-at-max, no-move headway hover, minus-over-cap, and odd loop counts; Traps line 61 also preserves the weekend headway hover clamp `Math.min(s.to, most)` (`schedule.tsx:227`) vs unclipped weekday `autoTrainsFor(...)` (`schedule.tsx:197-198`). Typing a lower count that is still above `cap` is also unclamped on weekdays (`setRowCount`, `world.ts:549`) and clamped on weekends (`setRowWeekendCount`, `world.ts:670`), which keeping each day's `setCount` preserves automatically.
   - **Odd weekend count on a two-way loop (sim check)**: `setRowWeekendCount` (`world.ts:670-681`) does not round up to `trainStep`, so an odd typed count shows odd while pending. In the sim, `settle_weekend_with` (`sim/src/track/world/settle.rs:868, 926-934, 8-10`) runs `even_loops` (`paired_count(n) = n + n % 2`) on any `paired()` loop and writes the even count back to `line_weekend[l].counts` and `line_x[l].weekend_counts` (`settle.rs:878-891`). Leaving this untouched here is fine.
   - **Commands, docs, budget**: `docs/code-map.md:459` has `lineTrips.ts`; Proof matches the App logic budget row (typecheck + 1 game run on typical save + 1 screenshot, no benchmarks/new tests); all worker commands are allowed in `worker_allowlist.py`.
   - **Overlap with T-7827, T-8014, T-7998, T-8035**: Safe to run beside all four without touching the same lines:
     - `T-7827` (`notes/T-7827-plan.md:58-65`): zero shared files.
     - `T-7998` (`notes/T-7998-plan.md:67-120`): zero shared files.
     - `T-8014` (`notes/T-8014-plan.md:3, 38-42`): shares `LineInspector.tsx` only in `TrainType` (`LineInspector.tsx:559`); T-8031 touches lines 168-196, 626, and 986.
     - `T-8035` (`notes/T-8035-plan.md:121`): shares `docs/code-map.md` only at line 171 (`intercity/selection.rs`); T-8031 touches line 459 (`ui/inspector/`).

## Goals
No goal tags in T-8031's head tag (`TASKS.md:798`).
goals: none further away

CHECK: PASS
