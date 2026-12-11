1.
VERDICT: simplest
Rows are derived on demand from each job's `cmd` via one shared `world_run.named_rows` helper (no duplicated row list except `rows` on unreadable `.ps1`/`build_city.py` commands), and `folded_into` writes `done` once in `exec_job`'s `end` ([T-6161-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6161-plan.md#L7-L29), [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L708-L715)).

2. edit time ok
World-data tooling only; no game code touched. `problems()` runs in `tick` only when a job is about to start ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L480-L502)) and reads `world_plan.json` only when a `--countries` or bare `--limit` step is present.

3. derived state: none
Row sets are computed from commands at check time; a folded job's `done` record is written once when its target finishes `done`, so `after`, `stalled.py`, and later `prune_backup` calls read standard `state.json` status.

4. visible: as asked
Player sees nothing; matches T-6161's goal ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L69-L71)).

4b. limits: ok
No fixed speed or memory stop rules. Replaces only the hand-fold bullet in [orchestrator-world.md](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator-world.md#L54-L56) with the automated check while keeping the held-for-her-look judgement.

5. gaps: two real gaps and three small edge cases to fix before building:
- **Missed reader of `notes/rebuildq.json` — [osm_sweep.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_sweep.py#L64-L83) and [osm_sweep.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_sweep.py#L113-L118)**: `osm_sweep.queue()` drops `REBUILDQ_JOB` (the finishing target `A`), but not a job `B` with `folded_into: A`. Because `world_run.py` sweeps downloads before `rebuildq.exec_job`'s `end()` marks `B` `done`, `queued_rows()` will still see `B`'s `cmd` and keep `A`'s OSM downloads on disk against the 15 GB `KEEP_MAX` cap (and `queued_rows()` also does not read `rows`). Fix: in `osm_sweep.queued_rows()` skip jobs with `folded_into` (their target already names those rows) and include `j.get("rows", [])`, and add [test_osm_sweep.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_osm_sweep.py) to the done command.
- **Unfinished-only scope for `folded_into`, `again_after`, and unreadable `rows` ([T-6161-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6161-plan.md#L27-L50))**: the plan specifies unfinished-only for overlap pairs, but not for the `folded_into` ("A is in the queue and unfinished"), `again_after`, or unreadable-command `rows` checks. Once `A` ends `done` (marking `B` `done`), both remain in `notes/rebuildq.json` (which also has 40+ finished `build_city.py` entries without `rows`); checking finished jobs would make `check()` and `tick()` immediately fail after `A` finishes. Fix: apply all of those checks only to unfinished jobs.
- **Small edge cases**:
  - `world_run.parse()` ([world_run.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L2066-L2068)) raises `IndexError` (not `SystemExit`) if a valued flag is the last argument; catch `(SystemExit, IndexError)`.
  - Walking `after` chains for `folded_into` / `again_after` needs a `seen` set to avoid infinite loops on a hand-edited cycle.
  - `prune_backup` ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L689-L692)) runs before `end()` ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L708-L715)), so if a folded job shares the same `task` as its target, `prune_backup` won't see it `done` yet (minor; skipping folded jobs in `prune_backup` or running it after `end` avoids even that).
- **Verified ok**: existing tests in [test_rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_rebuildq.py) and [test_stalled.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_stalled.py) won't break (`tick` tests mock `why_not`; `check` tests use `x.py`); `leftover()` ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L505-L516)) returns `bool(live)` so jobs `after` a folded job work while the target is live; `run()`'s `STOP` loop ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L527-L546)) handles `tick()` writing `STOP` cleanly.

CHECK: PASS WITH FIXES
