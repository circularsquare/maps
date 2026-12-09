# T-6002 plan: every queue end wakes the session responsible for it

Revision 4, after the Opus review FAIL (artifacts/trainworld/t6002/opus-review.md, 12 findings) and the Neon check of revision 3 (notes/T-6002-check.md). The builder resumes tree t6002.
- Revision 2 matched ends against a `--since` time stamp and counted a session as live when it was on an Orchestrator line.
- Revision 3 put a told mark on each end and worked out "settled" from a registry of armed watches. That flipped settled ends back whenever a watch exited or a session handed over, which re-fired old ends.
- Revision 4 stores `settled` on the end itself, at the re-arm, and deletes the watch registry.

## What the player will see

Nothing. This changes the rebuild queue's tooling and the orchestrators' rules only.

## Simplest model: each end is one record, told once and settled when its session re-arms

- **The invariant.** Every end inside the queue is one record in `data/work/rebuildq/state.json`. A record carries `ended`, `by` (the runner's starter) and, once a watch prints it, `told: {sid, at}`.
  - The ends covered: a job's end of any kind, a job or runner process gone, the runner's own end (nothing left, STOP, raised), and a spawn fault.
  - An end is **settled** when the session it was told to arms a watch again. Re-arming is the proof that the session woke.
  - That arm writes `settled: <stamp>` on every end with `told.sid == me` and no `settled`, under the lock. It is stored once and never cleared, so a watch exiting or a handover can't un-settle anything.
  - Every end is printed by some watch until it is settled. There is no `state["watches"]` at all.
- **Kept from revision 2 as built:**
  - `run --by` with `state["runner"]`, and `start` running on as the watch.
  - UUID-only ids, refused with a message naming the Orchestrator line.
  - `mark_dead` covering jobs and the runner; `rec["why"]` kept for faulted, not frozen and dead ends.
  - `status` showing the runner record.
  - `tell_not_frozen` deleted; stalled.py's dead watch code, `STOP_H` and docstrings deleted.
- **The watch.** `rebuildq.py watch --me <uuid>` polls every `TICK_S`. It never exits on an idle queue, and the re-arm is the same fixed command every time.
  - At arm, under the lock, it settles this session's told ends (above). Then it polls.
  - Each poll, under one lock:
    1. `mark_dead`;
    2. pick every end that is untold and `owner(by) == me`, plus, whatever its owner, every untold end whose `ended` is more than `GRACE_MIN` (10) ago and every told, unsettled end whose `told.at` is more than `GRACE_MIN` ago;
       - Grace runs from `told.at` for a told end, so a re-told end isn't taken from the session it was just told to while that session re-arms.
       - Stamps stay naive local time like every other queue stamp. A DST fall-back can delay a fallback by up to an hour once a year, which is accepted.
    3. set `told = {me, now}` on each;
    4. print one line each (`... | fallback: <sid8> did not pick it up in 10 min` when it is not this session's own), then the fixed re-arm line, and exit 0.
  - Two watches can't print the same end, because the second sees it told under the lock.
  - `--since` is gone, and with it the same-second and DST gaps (finding 7) and `start`'s since taken before launch.
- **Owner.** `owner(by)` is `by` if `by` is on an Orchestrator line, else the world-data orchestrator, else the trainworld one.
  - `orchestrator_session()` returns None unless the token matches `UUID_RE`, so a `local_...`, "(none)" or a typo on the world line falls back to the trainworld orchestrator (finding 3).
  - Liveness no longer depends on the line: a dead owner's ends reach the other orchestrator's watch after 10 minutes, with no watchdog and no transcript reads.
- **Every orchestrator keeps a watch armed at all times**, world and trainworld alike, so the fallback always has someone. It costs one state.json read a minute.
- **All watches dead.** `stalled.py lines()` (run at each wakeup) adds `queue: <id> <status> <ended>: told to <sid8|nobody>, not picked up` for each end left unsettled past `GRACE_MIN`.
  - `orch_watchdog.py`'s world check becomes `(agents or rebuildq.unsettled()) and quiet >= QUIET_MIN`. `unsettled()` applies `GRACE_MIN` itself, the same rule the watch uses: one function serves both.
  - Finding 4 stays closed without a watch registry. A healthy orchestrator's ends are told within a minute by its own armed watch and settled when it re-arms, so `unsettled()` is empty for it except within the grace window, and the watchdog also needs 60 quiet minutes. A live queue alone never counts.
  - The live-queue condition (`unwatched`) is **deleted**. A healthy orchestrator quietly waiting on a long job settles its ends by re-arming and never counts as busy, and a queue the trainworld orchestrator started doesn't count against the world one (findings 1 and 4).
  - With both sessions dead, the first unsettled end makes the world orchestrator busy, and it gets a successor within about 1-2 hours. That successor's watch prints the end as owner, since the dead session is no longer on the line, or as fallback.
  - The call is wrapped: an exception is stamped as `queue check failed: X` and counts as no unsettled ends, and the `agents` check still runs, so neither role's run aborts (finding 8).
- **Ends from before this landing.** A record with no `by` key was written by old code and counts as told, so the first watch doesn't print the whole history.
  - New exec code writes `by` even when it is None, so ends from a pre-landing runner's later spawns go to the world-data orchestrator.
  - Only jobs whose exec process started before the landing are missed. The landing orchestrator keeps its hand-written watch until those end.

**Findings 2-12, settled**, each with the test that fails while the bug is there:

| # | Fix | Test (fails with the bug) |
|---|---|---|
| 1 | told and settled marks; `unsettled()` in the watchdog; fallback after `GRACE_MIN` | `test_dead_owner_end_reaches_other_watch_after_grace`: an end owned by W, no watch of W, queue idle. T's watch prints nothing at 9 min and prints it as fallback at 11 min. `test_told_not_rearmed_is_retold`: told to W, W never re-arms, so T prints it after grace; W re-arms, so it is settled and nothing prints. `test_retold_end_waits_grace_from_told`: an end that ended 30 min ago and was told to T 2 min ago is not printed by W |
| 2 | `tick` passes `--spawn <token>` (uuid4 hex), and `begin()` stores `spawn`. `--by` and `--spawn` are optional, so a hand `exec <id>` with 2 arguments still works (`test_exec_two_args_still_runs`). Reap writes a fault only for a handle with a non-zero exit **and no record carrying its token**, never comparing pids (the venv launcher pid is not the child's) | `test_begun_job_killed_is_not_a_spawn_fault`: a begun record with pid 222 and token t, a handle with pid 111, token t, `poll()` 1. The result is no faulted record and no STOP; `mark_dead` gives "its process died". `test_crash_before_begin_is_a_fault`: no record with the token, `poll()` 1, so it is faulted with the stderr line, and STOP is written |
| 3 | `orchestrator_session` checks `UUID_RE` | `test_non_uuid_world_line_falls_back_to_trainworld`: the world line `session local_abc`, `by=X`, so T's watch prints it |
| 4 | `unwatched` deleted; the watchdog counts unsettled ends only | `test_queue_started_by_T_does_not_make_W_busy`: a runner with `by=T` live and no ends, so `unsettled()` is empty; the watchdog test with that state says "ok" |
| 5 | gone with the watch registry: `settled` is stored on the end at arm, and no pid of a watch is kept | `test_settled_stays_settled`: W told X, W re-arms (X settled), W's watch then exits on a new end Y, and W never re-arms again (a handover). T's watch after grace prints Y and never X |
| 6 | `start` prints `start_hidden.ps1`'s `pid N rc R`. With `rc != 0` it fails at once; otherwise it waits up to 120 s through `runner_up()`, a helper patched in tests in place of counting `is_held` calls (finding 12). On "did not start" it still continues as the watch, so a late runner is watched | `test_start_wmi_refusal_shown`: stub output `pid 0 rc 9`, so it prints rc 9 and doesn't wait. `test_start_late_runner_still_watched`: `runner_up` False, so the watch is still registered |
| 7 | `--since` deleted | `test_same_second_ends_both_printed`: two ends with the same `ended`, the second written after the first watch exits; the re-armed watch prints it |
| 8 | the watch catches, prints `watch raised X; re-arm: <cmd>` and re-raises; the watchdog wraps `unsettled()` | `test_watch_raise_prints_rearm` (patched `change_state` raises); `test_watchdog_survives_unsettled_raising` in test_orch_watchdog.py: both roles stamped |
| 9 | `change_state` writes only when `json.dumps(st)` after `fn(st)` differs from `json.dumps` of what it loaded. It compares the serialised state, not the file's text, so a fixture with other indentation doesn't force a write. Every writer gains | `test_quiet_poll_does_not_write`: state.json's mtime and bytes are unchanged after a poll with nothing to do |
| 10 | reap deletes `exec-<id>.err` after reading it, whether the exit was 0 or a fault | in `test_crash_before_begin_is_a_fault` and an exit-0 case: the .err is gone |
| 11 | keep the standby-file code removal in next_orchestrator.py: it finishes master's 0caef23cb, which removed the files and doc lines. The landing report and commit name it | none needed |
| 12 | the tests above replace `test_unwatched...` and the `is_held`-counting start test; the settling at arm is exercised through `watch()`, not by writing `settled` by hand | (this row) |

**Readers** (grep: rebuildq, state.json, watches, unwatched, told, Orchestrator:):
- **Unaffected:** `osm_sweep.py:118` reads only `jobs`. `board/build.py:216` reads `status --json`. `stalled.py` reads through `snapshot()`, and gains its unsettled line.
- **`orch_watchdog.py:506`:** `unwatched` becomes `unsettled`.
- **Deleted from the tree's revision 2 code:** `state["watches"]`, its `finally` pop, `unwatched()` and the `--since` handling. A state.json that already has a `watches` key from tree testing is ignored, and the builder drops it at its next write.
- **Docs:**
  - docs/orchestrator-world.md Runs: the hand-written watch rule (lines 58-64) and the .cmd line (72-73) become 3 lines: `start --by`; a watch always armed, re-armed after each wake; whose an end is.
  - docs/orchestrator.md:158: the trainworld orchestrator also keeps `watch --me <its uuid>` armed, as the fallback.
  - docs/world-run.md:377: the tell.py clause is cut.

## Same tree, one landing, about 45-60 min more

- Less code than revision 2: `--since`, `unwatched`, its live-queue logic and the watch registry go.
- Added: the told and settled marks, `--spawn`, the grace fallback, the write-on-change in `change_state`, `runner_up` and about 13 tests.
- Revision 2 took about 85 min; this one is under 150 in total, so it stays one landing.

## Files, tests, done

- `--files` as before: trainworld/tools/rebuildq.py, trainworld/tools/stalled.py, trainworld/tools/test_rebuildq.py, trainworld/tools/test_stalled.py, trainworld/tools/ops/next_orchestrator.py, trainworld/tools/ops/orch_watchdog.py, trainworld/tools/ops/test_orch_watchdog.py, trainworld/docs/orchestrator-world.md, trainworld/docs/orchestrator.md, trainworld/docs/world-run.md.
- **Tests:** the table above, plus the revision 2 tests the review passed: owner order, `mark_dead` marking once, the runner dying, `run` recording stopped and raised, `local_` refused, `status`. Also `test_legacy_record_without_by_is_told` and a stalled.py `unsettled line` test.
- **Done command** (a worker may run it): `venv\Scripts\python.exe -m unittest trainworld/tools/test_rebuildq.py trainworld/tools/test_stalled.py`, then `node trainworld/checks/gates.mjs --change tooling`.
- **At landing, the orchestrator:**
  1. runs `venv\Scripts\python.exe -m unittest trainworld/tools/ops/test_orch_watchdog.py`, which workers may not run;
  2. arms `watch --me <uuid>` and keeps its hand-written watch until the jobs already in flight end;
  3. tells the trainworld orchestrator to arm its own watch;
  4. once the runner has ended, starts it again only with `start --by`;
  5. deletes the two hand-written .cmd files (artifacts/trainworld/rebuildq/runner.cmd, artifacts/trainworld/scratch/orchestrator/rebuildq-run.cmd).

## Plan check answers

- VERDICT: simplest. One record per end, with `told` and `settled` stored on it, and a re-arm settles. No time-stamp matching, no watch registry, no live-queue rule and no transcript reads.
- Edit time ok: tooling only.
- Derived state: none. `told` and `settled` are stored once under the lock, and neither is ever cleared.
- Visible: as asked (nothing).
- Gaps:
  - Ends of exec processes started before the landing (no `by` key) are left to the hand-written watch.
  - A session busy in one foreground step for more than 10 minutes may be told twice: the fallback watch fires too. That is harmless, and the line says why.
  - A world run started outside the queue is not covered.

Neon check of revision 3 (notes/T-6002-check.md, FAIL "simpler exists"): adopted. `settled` is stored at the re-arm and `watches` is deleted. Its three small points are settled above:
- grace runs from `told.at` for a told end and from `ended` for an untold one;
- `unsettled()` applies the grace itself, and the watchdog keeps its `agents` check when that call raises;
- write-on-change compares the serialised state.

Its two test asks are in: `test_settled_stays_settled` and `test_exec_two_args_still_runs`.
