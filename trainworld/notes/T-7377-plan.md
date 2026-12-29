# T-7377: Paused world runs start again when the landing ends

From reading master on 12-28. Read only, no tests run. [R] read in the code, [I] inferred.

## Still needed? Yes [R]
`trainworld/TASKS.md:489-492`, landing B of `trainworld/notes/T-7366-plan.md:84-96`.
T-7324's verdict on 12-24 was **grouping stays**. `simOwed` and the lock across trees have since gone (`trainworld/notes/T-7324.md:26-44`). The wait to start B is over.

## Now [R]
- `finishRound` and `land` call `jobRefusal` before checks. A busy tree is set aside or refused. Dry runs warn (`trainworld/checks/agent-tree.mjs:1006-1015,1593-1607,1848-1872`).
- `busy` checks pipeline code except Markdown and committed outputs, `JOB_CHECKS` and `countryIncome.json`. It names live queue jobs and separately held batches (`trainworld/tools/rebuildq.py:383-402`).
- `publish` tests, takes `landing.lock`, stages each member and asks again. A refusal throws (`trainworld/checks/lib/landing.mjs:111-124`).
- Nobody in that code pauses a job. The orchestrators exchange “pause for T-x” and “landed”, with a 10-minute fallback and a 30-minute limit (`trainworld/docs/orchestrator.md:112-114`, `trainworld/docs/orchestrator-world.md:86-95`).
- `pause` writes queue STOP. `pause_reason` and `why_not` prevent starts. `run` exits after running jobs end (`trainworld/tools/rebuildq.py:505-518,723-749,1501-1506`).
- `run_report.stop` resolves a queued batch to its job. `stop_job` writes an attempt-specific request or kills the recorded process tree with `--now` (`trainworld/pipeline/run_report.py:71-99`, `trainworld/tools/rebuildq.py:841-855`).
- `exec_job` records `stopped`. `recorded_status` and `job_status` keep it finished, even after STOP disappears (`trainworld/tools/rebuildq.py:114-116,460-475,962-965`).
- Success or failure releases the landing lock in `runLandingRound`'s `finally`. On death `lock_file_live` discounts the dead owner (`trainworld/checks/agent-tree.mjs:1184-1207`, `trainworld/pipeline/shared_lock.py:305-324`).
- **All three leave STOP and the stopped job alone.** `again` forgets the attempt and `run` clears STOP. Neither follows automatically (`trainworld/tools/rebuildq.py:727-735,758-784,1507-1508`).
- The merge window has no PID and doesn't pause the queue (`trainworld/checks/agent-tree.mjs:1103-1107`, `trainworld/pipeline/shared_lock.py:305-309`).

## The rule
**A landing owns a temporary wait. Only a person or a fault can leave the queue stopped.**

1. Keep `busy`'s one file list. Remove the early world refusal from real `finish` and `land`, retaining red refusals, dry warnings and failures of the probe itself. Run checks first.
2. At `publish`, on live work, release `landing.lock` before waiting. A finishing job can itself need that lock for sync (`trainworld/tools/rebuildq.py:943`). Keep one `data/work/landing-pause/<pid>.json` per waiting landing with PID, since and tree.
3. Read these with `shared_lock.lock_file_live`. `why_not` bars new starts while any lives. Check again in `exec_job.begin` for a spawn already in flight (`trainworld/tools/rebuildq.py:870-883,911-912`).
4. With a live runner, request a cooperative stop of restartable queue jobs. Record the landing as the cause on that attempt. Never write queue STOP. A manual stop wins.
5. Give that attempt a distinct nonterminal `paused` result. `job_status` reports blocked while its owner lives, then applies ordinary eligibility. Keep it out of `FINISHED` so `begin` accepts it. `leftover` already keeps blocked jobs alive (`trainworld/tools/rebuildq.py:709-720,874`).
6. Recheck under `landing.lock` before merging. Remove the marker on release, failure or timeout. Death needs no cleanup to resume. Keep grouping, retry limits and WASM lock order.
7. Wait for hand runs, missing runners and kits without restart support. At 30 minutes refuse and release the wait. **On the edge:** B's automatic `--now` after 10 minutes requires proof a solve isn't swapping or a kit retiring. I found no such proof. Keep those exclusions (`trainworld/docs/orchestrator-world.md:90-94`).
8. No queued kits today (`trainworld/notes/rebuildq.json:1-4`). Defer `TW_JOB_STAGE` until a kit needs it. Preserve solve-stage restrictions after simulation changes (`trainworld/docs/world-run.md:395-401`, `trainworld/notes/handoff-world.md:63`).
9. Preserve explicit job holds, expired holds awaiting review, fit holds and the independent 1.2 “synced” or “undone” instruction (`trainworld/tools/rebuildq.py:439-457,481-485`, `trainworld/docs/world-run.md:555-559`, `trainworld/notes/handoff-world.md:20`).
10. Replace the landing message exchange and `busy`'s manual advice. Keep manual pause, release coordination and her 30 minutes. The old handoff lines are already gone (`trainworld/notes/handoff-world.md:6-9`).

## T-8207
Six is right (`trainworld/tools/tasks.py:113-115`, `trainworld/tools/startlist.py:263-266`). `trainworld/board/test_watch.py:21` sets seven for its own tests.
One line at `trainworld/board/test_running_now.py:305` — `self.assertIn(f"idle: 1 of {tasks.TARGET_AGENTS} working.", before[3])`

## Tests
- `trainworld/tools/test_rebuildq.py:220-250,676-727,862-877` — success, failure, dead owner, two owners, timeout, late spawn, live runner retries next tick, manual stop and independent holds survive, hand run and unsupported kit untouched.
- `trainworld/checks/landing-commit.test.mjs:76-120,275-285` — checks first, wait unlocked, recheck locked, release on throw, grouped publication once.
- Count a landing pause as an interrupted attempt in `trainworld/tools/stalled.py:46-77`. `trainworld/tools/run_history.py:501-533` counts agent launches, so leave it alone.

## Done when
`venv/Scripts/python.exe -m unittest trainworld.tools.test_rebuildq trainworld.board.test_running_now`
`venv/Scripts/python.exe -m unittest discover -s trainworld/board`
`node --test trainworld/checks/landing-commit.test.mjs`
`node trainworld/checks/gates.mjs --change tooling`

## Production files
- `trainworld/tools/rebuildq.py#*`
- `trainworld/checks/agent-tree.mjs#*`
- `trainworld/checks/lib/landing.mjs#publish`
- `trainworld/tools/stalled.py#tries`
- `trainworld/tools/test_rebuildq.py#*`
- `trainworld/checks/landing-commit.test.mjs#*`
- `trainworld/board/test_running_now.py#test_display_only_watch_count_and_overlap_unchanged`
- `trainworld/docs/orchestrator.md#*`
- `trainworld/docs/orchestrator-world.md#*`
- `trainworld/docs/world-run.md#*`

VERDICT: simplest
