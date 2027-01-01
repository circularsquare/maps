VERDICT: simplest

1. **Simpler model & rule:**
   The plan uses `cores.py`'s existing fair waiting line (`cores.py:536-553`, `665-737`) instead of adding a second queue, and keeps the old pre-check only for `gives_way: true` as required by `T-8332`'s Goal ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L34-L36)).
   rule: A ready queue job takes its place in `cores.py`'s waiting line in queue order; exceptions: a job with `"gives_way": true` starts only when no claim waits and room is free now (keep — explicitly required by T-8332's Goal for big overnight runs).

2. **Edit time:**
   edit time ok
   Only Python world-queue tooling and board/status display are touched; no `app/` or `sim/` code runs during edits.

3. **Derived state:**
   derived state: none
   Waiting status is stored once on the job's existing record in `data/work/rebuildq/state.json` (and `cores-waiting.json` is already owned by `cores.py`), and `exec_job` calls `why_not` directly after grant instead of duplicating its checks.

4. **Player-visible & controls:**
   visible: as asked
   controls: none new
   Internal tooling and board status only; the player sees nothing.

5. **Limits, refusals & track rules:**
   limits: ok
   No fixed speed/memory stop rule and no track rules touched. Loosening the two core pre-checks in `why_not` ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L523-L525), [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L544)) to `gives_way: true` is the task's goal; all other refusals (pause, landing, disk, overlap, packs lock, 8800 build, world pool full) remain for all jobs, and `gives_way: true` keeps both core refusals.

6. **Gaps:**
   gaps: missing production files for readers of `"running"` / `status_data()`, internal `rebuildq.py` readers of `"running"`/`started` not called out, one unapproved existing test expectation (`test_cap_full_waits`), `subprocess.run` claim mocks in `test_rebuildq.py`, and missing docs heading for new tests.
   - **Readers missing from `## Production files` ([T-8332-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8332-plan.md#L27-L29)):**
     - [board.js](file:///C:/Users/anita/projects/maps/trainworld/board/board.js#L717-L731): `rebuildQueue()` renders `q.running` with only `r.id`, `taskLink(r.task)`, and `ago(r.started)` (it ignores `r.why`, and drops any status outside `running`/`ready`/`blocked`/`waits`). Showing `"waiting for cores"` on the board line requires editing `trainworld/board/board.js`.
     - [handoff.py](file:///C:/Users/anita/projects/maps/trainworld/tools/handoff.py#L586) and [handoff.py](file:///C:/Users/anita/projects/maps/trainworld/tools/handoff.py#L617-L629): gates urgent jobs on `URGENT_QUEUE_STATUSES = ("running", "failed", "stopped", "not frozen")` and prints `[r['status']]`. Needs updating whether a new status is added or `[running]` is suppressed for waiting jobs.
     - [stalled.py](file:///C:/Users/anita/projects/maps/trainworld/tools/stalled.py#L77-L80) and [stalled.py](file:///C:/Users/anita/projects/maps/trainworld/tools/stalled.py#L99-L106): if `status == "running"` with `started` unset until grant, it prints `"running for ?, try 0"`; if a new status is used, it falls into the `else` (`"ready"`) branch.
   - **Internal `rebuildq.py` readers of `"running"` / `started` to handle:**
     - `busy()` ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L392-L394)): treating a waiting-for-cores job as `live` would block landings before the job starts (contradicting plan item 2's landing-while-waiting case) and format `started None`.
     - `stop_job()` ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L845-L855)): on `force` (`--now`), reads `rec["started"]` (unset until grant) and writes `status="stopped"` + `log_end(rec)` instead of leaving a waiting job ready (plan item 5).
     - `status()` ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L1125)): calls `age(r['started'])` whenever `r["status"] == "running"`, which raises `TypeError` on `None`.
     - Item 4 ("no other job starts while one waits in line") should also be reflected in `why_not` (or `status_data`), otherwise [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L1096-L1102) and [stalled.py](file:///C:/Users/anita/projects/maps/trainworld/tools/stalled.py#L100-L105) will report the next ready job as `"starts at the next tick"`.
   - **Existing tests & mocks:**
     - `test_cap_full_waits` ([test_rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_rebuildq.py#L303-L307)) expects `why_not` to refuse an ordinary job when cap is full (`cap=10, claimed=8`). Plan line 22 only pre-approved changing "waiting claim" expectations (none exist on master); approve updating `test_cap_full_waits` to test `gives_way: true` vs ordinary.
     - Seven tests in [test_rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_rebuildq.py#L143) (also lines 325, 460, 587, 788, 1005, 1149) mock `rebuildq.subprocess.run` to intercept `cores.py claim`; if `exec_job` switches to `Popen` to poll `STOP`/`job_stop` while waiting (item 5, since `--timeout 0` does not wait in [cores.py](file:///C:/Users/anita/projects/maps/cores.py#L731-L736)), keep a clean seam or update those mocks.
   - **Docs heading & allowlist:**
     - Name the docs heading the new `test_rebuildq.py` tests will cite (e.g., `docs/world-run.md` "Rules for any data run").
     - Checked [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L67) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L86) directly (read-only session cannot invoke python): `python -m unittest trainworld/tools/test_rebuildq.py` is allowed; `rebuildq.py` is in `REFUSED_SCRIPTS`, matching the plan's ban on `rebuildq.py run`. No game checks or benchmarks apply.

## Goals

- No `{goal:...}` tag on `T-8332` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L34)).
- Checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md): goals: none further away.

CHECK: PASS WITH FIXES
