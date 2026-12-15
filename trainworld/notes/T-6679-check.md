VERDICT: simplest
Extracting `tasks.launch_refusal` from `cmd_launch` ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L748-L796)) and calling the existing `finish` guards (`run_history.busy_trees`, `tasks.open_work`, `reports.unfiled_refusal`, `tasks.blocker`) directly from `watch.land_lines` ([watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L240-L264)) eliminates duplicated readiness/launch logic, and keying dedupe on `tree:report-id` / named task ids avoids extra state files.

2. edit time ok
Tooling only (`board/watch.py`, `tools/tasks.py`, tests, orchestrator docs); no game, sim, app, or save code is touched.

3. derived state: none
`notes/watch-state.json` already holds `told.land`, `last_idle`, and `last_upnext` owned solely by `watch.tick` ([watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L450-L517)); changing their stored values from whole lines to `tree:report-id` pairs and dedupe keys adds no new synced state.

4. visible: as asked
No player-facing changes; orchestrator watch lines only.

4b. limits: ok
No speed/memory stop rules and no game penalties or track rules removed. The one deleted test assertion ([test_watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_watch.py#L115), `told` cleared on shrink) is named in Deletes and directly tested the old repeat-alert behavior.

5. gaps: unlisted callers/readers and return-type break on `idle_line()` / `upnext_line()`, plus two minor implementation/fixture details:
- **Unlisted readers**: [test_upnext_short.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_upnext_short.py#L59-L66) calls `watch.idle_line()` and [test_upnext_short.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_upnext_short.py#L78-L90) calls `watch.refill_line(...)`; neither file nor `refill_line` is in the Readers table or Production files.
- **Return-type break**: changing `idle_line()` to return `(line, key)` instead of `str | None` breaks [watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L533) (`main` prints a tuple, and `#main` is not in Production files), [test_upnext_short.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_upnext_short.py#L59) (`assertIn("running 1 agents", line)` fails on a tuple), and [test_watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_watch.py#L142-L178) / [test_watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_watch.py#L253-L293) (callers expect `str` and tick mocks return `str`). Similarly, `tick` ([watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L502-L514)) loops uniformly over `idle_line` and `upnext_line`; if `upnext_line` also returns `(line, key)`, [watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L535) and [test_watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_watch.py#L200-L322) break. Fix: keep `idle_line()` and `upnext_line()` returning `str | None` and have `tick` call a private `(line, key)` helper (or extract the key from the line), or update `watch.py#main`, `test_upnext_short.py`, and all `test_watch.py` callers/mocks and add them to Production files.
- **Minor details**: `brief.production_files` ([brief.py](file:///C:/Users/anita/projects/maps/trainworld/tools/brief.py#L441-L461)) returns `(None, notes)` when a plan has no `Production files` heading, so `next_launch` must pass `files or []` to `tasks.launch_refusal`; in `LandTest` ([test_watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_watch.py#L84-L95)), the rewritten fixture must create `TASKS.md` (for `tasks.ends_of` -> `open_heads`, [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L219)) and pass `task=f"T-{tree}"` to `box.add(...)` (for `tasks.newest_report`, [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1127)). Done command (`pytest` + `gates.mjs --change tooling`) is ok.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1081) carries no `{goal:...}` tag; this tooling-only change moves no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) further away.

CHECK: PASS WITH FIXES
