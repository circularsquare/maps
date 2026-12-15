VERDICT: simplest
Wait state stays in its existing single owners ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md), `notes/asks.json`, `changelog/v*.json`, `notes/rebuildq.json`), read through one `tasks.wait_items` helper with no tag-repair step, and using `job.task` in [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L17) avoids duplicating job links in `{after:}`.

2. edit time ok
Tooling only ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py), [build.py](file:///C:/Users/anita/projects/maps/trainworld/board/build.py), [board.js](file:///C:/Users/anita/projects/maps/trainworld/board/board.js)); `ends_of` reads each store once per command, not per task, and touches no game/sim/app code.

3. derived state: none
All four sources are already authoritative on disk and read on demand; no mirrored or repaired state is added.

4. visible: as asked
No player-visible game change; the board changes match T-6600's Goal ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1041-L1043)).

4b. limits: ok
No speed or memory stop rules; no penalties, rules, or test limits are loosened or removed.

5. gaps: four small gaps in callers, signatures, and board display (done command and `testroot` fixture are sound; no edit pricing touched):
- **Missed `task_status` callers:** [history.py](file:///C:/Users/anita/projects/maps/trainworld/board/history.py#L50) (`build.task_status(t, {})`) and [task_tree.py](file:///C:/Users/anita/projects/maps/trainworld/tools/task_tree.py#L129) (`build.task_status(t, busy)`) are missing from the plan's Readers table and Production files. Default `ends=None` in [build.py](file:///C:/Users/anita/projects/maps/trainworld/board/build.py#L183) (and optionally pass `ends` in `task_tree.py:129`) so neither breaks with `TypeError`.
- **`_is_waiting` / `build_running` call order and `rebuild_queue()` shape:** [build.py](file:///C:/Users/anita/projects/maps/trainworld/board/build.py#L505) calls `_is_waiting` inside `build_running`, which [test_running_now.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_running_now.py#L124) (and lines 152, 160, 281, 298, 306) calls without `ends`; default `ends=None` on `build_running` / `_is_waiting`. In `main()`, `rebuild_queue()` is currently called at [build.py](file:///C:/Users/anita/projects/maps/trainworld/board/build.py#L689), after `build_running` (`:603`) and `task_status` (`:631`), so it must move earlier; also `rebuild_queue()` returns `{"jobs": [{"id", "task", "status", "why", ...}]}` ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L898)), whereas `rebuildq.snapshot()` returns `[(job, status, why)]` ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L357)), so `ends_of` must accept both shapes (or normalize `queue_rows`).
- **`wait_items` and `blocker` need `tid`:** [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L217) (`heads_of`) omits the task id from `rest`, so `wait_items(rest, ends)` and `blocker(rest, ends)` ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L322), `:484`, `:502`) need `tid` passed in to look up the task's own unfinished rebuild jobs in `ends`.
- **Board display of queued jobs and mixed `{after:}` tags:** [T-6600-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6600-plan.md#L79) says a data task shows its queued rebuild as its wait, but the Changes section for [build.py](file:///C:/Users/anita/projects/maps/trainworld/board/build.py) and [board.js](file:///C:/Users/anita/projects/maps/trainworld/board/board.js#L1230-L1325) only handles ask ids and versions, not `DATA.rebuildq.jobs` (or a job list on `t`). Also `board.js:1235` and `1311` only split pure `T-\d+` strings and must split mixed `{after:}` items (e.g. `T-1 and a-...`) the same way `after_items` does.

6. No `{goal:...}` tag on T-6600 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1041)).
goals: none further away

CHECK: PASS WITH FIXES
