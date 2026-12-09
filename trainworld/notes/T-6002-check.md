VERDICT: simplest
(Neon check of 12-09 16:30, verdict lines below unchanged; its PASS WITH FIXES gaps were folded into T-6002-plan.md by the planner at 16:45.)

1. **VERDICT: simplest**
   Storing every end (job and runner) once in `data/work/rebuildq/state.json` with `ended` and `by`, folding `start` into `watch`, and deleting the dead `stalled.py` watch paths plus `tell_not_frozen` is the smallest model that works without adding files or a second notice channel.

2. **edit time ok**
   Only pipeline/queue tooling (`tools/rebuildq.py`, `tools/stalled.py`, `tools/ops/next_orchestrator.py`, their tests) and orchestrator docs are touched; `sim/` and `app/` are untouched.

3. **derived state: none**
   `ended` and `by` are stored once when written, dead PIDs are converted to a stored `ended` record once under the state lock (`mark_dead`), and `owner(by)` is read on demand from the handoff files rather than cached.

4. **visible: as asked**
   Nothing visible to players (tooling and orchestrator docs only).

5. **gaps: 6 concrete gaps (1 test breakage, 3 failure-path holes, 2 small implementation details)**

   - **Readers of `state.json` and moved/deleted symbols (grepped):**
     - `rebuildq/state.json`:
       - [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L121), [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L153) (`load_state`, `change_state`, `snapshot`, `status`)
       - [osm_sweep.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_sweep.py#L118) (`read(.../state.json).get("jobs", {})` — unaffected by top-level `"runner"`)
       - [build.py](file:///C:/Users/anita/projects/maps/trainworld/board/build.py#L218) (calls `rebuildq.py status --json` — unaffected)
       - [stalled.py](file:///C:/Users/anita/projects/maps/trainworld/tools/stalled.py#L128) (via `rebuildq.snapshot()` — unaffected)
       - [test_watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_watch.py#L123), [test_watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_watch.py#L132) (dummy file for `shared_check` — unaffected)
     - Deleted/moved symbols:
       - `tell_not_frozen`: only [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L525), [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L550).
       - `queue_lines`, `watch_lines`, `tell_new`, `end_reason`: only [stalled.py](file:///C:/Users/anita/projects/maps/trainworld/tools/stalled.py#L13), [stalled.py](file:///C:/Users/anita/projects/maps/trainworld/tools/stalled.py#L179-L228) and [test_stalled.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_stalled.py#L83-L129). Note [stalled.py](file:///C:/Users/anita/projects/maps/trainworld/tools/stalled.py#L27) (`STOP_H = 2`) and docstrings at lines 2 and 13 also become dead and should be cleaned up.
       - `plain_reason`, `EXIT_RE`: only [stalled.py](file:///C:/Users/anita/projects/maps/trainworld/tools/stalled.py#L30), [stalled.py](file:///C:/Users/anita/projects/maps/trainworld/tools/stalled.py#L62-L121), [stalled.py](file:///C:/Users/anita/projects/maps/trainworld/tools/stalled.py#L200) (safe to move to `rebuildq.py` and import in `stalled.py`).

   - **Done command:**
     - `venv\Scripts\python.exe -m unittest trainworld/tools/test_rebuildq.py trainworld/tools/test_stalled.py` and `node trainworld/checks/gates.mjs --change tooling` are both allowed for Gemini and Claude workers by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L60), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L158-L165), and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L315) (`test_rebuildq.py` does not match the `[/ ]rebuildq.py` refusal).

   - **What breaks (tests/callers):**
     - [test_rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_rebuildq.py#L154) (`test_unchanged_fault_keeps_the_queue_stopped_without_a_why`) calls `rebuildq.run()` with no `by`. Making `run` refuse without `by` will either raise `TypeError` or return `1` for missing `--by` instead of exercising the unchanged-fault guard. Update that test to pass `by=...`.

   - **Failure paths that still reach nobody:**
     1. **World orchestrator dies/freezes with no board agents (only a queue job running):** the plan assumes [orch_watchdog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/orch_watchdog.py#L504-L507) replaces a stalled world orchestrator on `handoff-world.md`. It does **not** unless `role_agents()` finds world-line agents in `board-live.json` (or a usage-limit error). With no board agents, the watchdog stamps `ok` forever, the dead session stays on `Orchestrator:`, `owner(by)` never falls back, and nobody is woken. (Either add live queue jobs/runner to `orch_watchdog.py`'s world quiet check, or accept and file it explicitly.)
     2. **Spawn fault in `tick()` before `exec_job`'s `begin()`:** [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L339) spawns `exec` with `stdout=DEVNULL, stderr=DEVNULL`. If `exec` crashes before `change_state(begin)` (import/syntax/argv error, or `job is None`), nothing is written to `state.json`, the job stays `ready`, and `tick()` silently retries it every minute without waking `watch`.
     3. **`start` -> `watch` startup window:** `start` waits up to 15 s for `rebuildq-runner` and then enters `watch` with default `since = watch's start`. An end occurring during those seconds (or within the same 1-second `stamp()` tick) is missed by `ended > since` (and if another job is running, "queue idle" won't catch a runner crash in that window either). Capture `since` before launching `run.cmd` (or handle same-second boundary).
     4. **Runner crash/STOP during a handover gap:** the plan relies on `rebuildq.py status` at takeover for pre-takeover ends and only arms `watch` when the queue is live. Currently [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L630) only prints `runner: running|not running` and omits `state["runner"]` (`ended`, `why`), so a runner exception/death/STOP during handover isn't shown by `status`.
     - *(Checked and OK: `watch` dying exits the background shell and wakes its session; runner killed while a job runs still lets `exec_job` write its own end and `mark_dead` records the dead runner; `exec_job` killed before `end()` is caught by `mark_dead`.)*

   - **Two small implementation details to specify:**
     - [handoff-world.md](file:///C:/Users/anita/projects/maps/trainworld/notes/handoff-world.md#L3) lists two IDs (`session <uuid> (app local_...)`); document that `--by`/`--me` take the UUID (first token after `Orchestrator: session `, matching [orch_watchdog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/orch_watchdog.py#L471)) so an app session doesn't pass `local_...` and miss `owner(by) == me`.
     - Reason text: `state["runner"]` has no `log`, and `faulted`/`not frozen`/`its process died` carry the real reason in `rec["why"]`; keep `rec["why"]` for those instead of calling `log_reason(log)` unconditionally.

CHECK: PASS WITH FIXES
