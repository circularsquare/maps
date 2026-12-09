# T-6002 plan: every queue end is a message to the active orchestrator

Revision 5. This is Anita's call (12-09): a direct message, sent at once, to whoever the handoff files record as the active orchestrator. There is no aliveness check, no grace period and no watch.
- Revisions 2 to 4 (a background watch, told and settled marks, the watchdog change) are dropped.
- The builder resumes tree t6002. What its diff loses is listed below.

## What the player will see

Nothing. This changes the rebuild queue's tooling and the orchestrators' rules only.

## Simplest model: the process that sees an end sends one message

- **The invariant.** Each queue process sends exactly one message when its unit ends:
  - `exec_job`, when its job ends, whatever the status: done, failed, faulted or not frozen;
  - `run()`, when it returns, for any reason: nothing left to start, stopped (STOP), raised (the exception), refused because a runner is already running, refused over STOP without a why;
  - the runner's `tick`, for what it finds: a job process that died (`mark_dead`) and a spawn fault (an exec that crashed before `begin()`).
  - Nothing else reports an end. A message is sent to whoever is the orchestrator now, so no starter or `by` is recorded.
- **Where a message goes**: `inbox.send(text)` in a new `tools/inbox.py`, about 50 lines.
  1. Try the world-data orchestrator's inbox, then the trainworld orchestrator's.
  2. Each inbox is `data/work/inbox-<role>.json`, holding `{sid, pipe, token, at}`. It is untracked (`data/` is gitignored, checked with `git check-ignore`), and she OK'd keeping the token there.
  3. A send opens the pipe `r+b` and writes, in one write, `{"type":"auth","token":T}\n{"type":"user","message":{"role":"user","content":TEXT}}\n` (the tested probe's format).
  4. A missing file, or an OSError on opening or writing, moves on to the next inbox.
  5. When both fail, the message is appended to `data/work/inbox-unsent.jsonl`.
  - The text is one line: `rebuildq: <id> (<task>) <status>: <why> | log <path>`.
    - `why` is `rec["why"]` for faulted, not frozen and dead ends; `rebuildq.log_reason(log)` for failed; and the runner's reason for the runner.
    - Sent to the trainworld inbox, it adds "the world-data orchestrator's inbox did not answer; pass it on if it isn't yours".
    - When an exec ends and the runner lock is no longer held, its message adds "no runner is running; N jobs ready". That covers a runner killed while a job ran.
- **Recording the inbox.** `inbox.record()` runs inside `handoff.py status`, both modes, at the top.
  - Both orchestrators already run that at takeover and at every wakeup, from their own shell. Its environment has `CLAUDE_CODE_SESSION_ID`, `CLAUDE_CODE_MESSAGING_SOCKET` and `CLAUDE_CODE_MESSAGING_TOKEN`; a subagent's shell carries its parent's, checked in a helper.
  - For each role in `next_orchestrator.ROLES` whose Orchestrator line names this session id (`orchestrator_session`, UUID only, already in the tree), it writes that role's inbox file atomically.
  - A session on no line records nothing. A Gemini worker has no such variables, so it records nothing either.
  - Rewriting the file at each wakeup keeps it current if the app restarts with a new pipe.
  - `record()` then flushes `inbox-unsent.jsonl` to the inbox it just recorded, as one message, and deletes the file. If that send fails, status prints the backlog lines. So stalled.py needs nothing new, and the backlog is seen at the next wakeup of either orchestrator.
  - The one-line rule: takeover step 2 runs `handoff.py status` before the claim, so orchestrator-world.md and orchestrator.md each get "run `handoff.py status` again right after claiming the file: it records your inbox". No skill edit.
- **Kept fixes from revisions 2-4** (Opus review findings 2, 9 and 10, and 11):
  - spawn token: `tick` passes `--spawn <uuid4 hex>` and `begin()` stores `spawn`. The reap faults only a handle that exited non-zero with no record carrying its token, never by pid, and then writes STOP. `--spawn` is optional, so a hand `exec <id>` still works.
  - write-on-change: `change_state` writes only when `json.dumps(st)` differs before and after `fn`.
  - the reap deletes `exec-<id>.err` once it has read it.
  - module-level `mark_dead`, which returns the newly dead ids so `tick` sends once each.
  - `log_reason` and `EXIT_RE` moved from stalled.py; `tell_not_frozen` deleted; stalled.py's dead `queue_lines`, `watch_lines`, `tell_new`, `end_reason`, `STOP_H` and old docstrings deleted.
  - the standby-file removal in next_orchestrator.py and test_orch_watchdog.py `test_briefs_and_titles_by_role`. It finishes master's 0caef23cb and is named in the commit.

**Removed from tree t6002's diff** (as built in r-cf17a162; anything built since from revisions 3 and 4 goes too):
- **rebuildq.py:**
  - `start`, run.cmd writing and the lock wait;
  - `watch` and `--since`; `state["watches"]`; `unwatched()`;
  - `owner()` and `check_session` (`--by`/`--me` UUID checks);
  - `run --by`, `by` on job records, and `tick(by)` / `exec --by`;
  - `state["runner"]`, the runner's part of `mark_dead`, and the runner record in `status` / `status --json` (`runner_record`);
  - any told or settled code.
- **orch_watchdog.py:** the `unwatched` hunk and its test in test_orch_watchdog.py. orch_watchdog.py then has no T-6002 change.
- **test_rebuildq.py:** the `Watch` class (10 tests). `run(by=...)` at line 154 goes back to `run()`.
- **Docs:** the start/watch rule lines. orchestrator-world.md Runs lines 58-64 become two lines: "Every end inside the queue reaches the world-data orchestrator (else the trainworld one) as a message from rebuildq at once (her 12-09 words kept). `handoff.py status` records your inbox: run it right after claiming." Lines 72-73 keep the .cmd and start_hidden runner start, unchanged. orchestrator.md:158 gets the record line only.

**Readers:**
- **Unaffected:** `osm_sweep.py:118` reads only `jobs`. `board/build.py:216` reads `status --json` (back to its old shape). `stalled.py` uses `log_reason`.
- `handoff.py` gains the `inbox.record()` call; `next_orchestrator.orchestrator_session` is used by it.
- Inbox files are read only by `inbox.py`.
- docs/world-run.md:377: the tell.py clause stays cut.

## Same tree, one landing, about 40-55 min

Mostly deletions in the tree. Added:
- inbox.py, about 50 lines, with `test_inbox.py`;
- the `send` calls at three ends (exec end, run's `finally` and refusals, tick's reap and `mark_dead`);
- the `record()` call in handoff.py.

## Files, tests, done

- `--files`: trainworld/tools/inbox.py, trainworld/tools/test_inbox.py, trainworld/tools/rebuildq.py, trainworld/tools/test_rebuildq.py, trainworld/tools/stalled.py, trainworld/tools/test_stalled.py, trainworld/tools/handoff.py, trainworld/tools/ops/next_orchestrator.py, trainworld/tools/ops/orch_watchdog.py (reverted to master), trainworld/tools/ops/test_orch_watchdog.py, trainworld/docs/orchestrator-world.md, trainworld/docs/orchestrator.md, trainworld/docs/world-run.md.
- **Tests** (each fails with its bug present):
  - `test_inbox.py`:
    - `test_record_only_for_the_line_session`: env sid on the world line writes inbox-world.json; a sid on no line writes nothing;
    - `test_send_payload_one_write`: the "pipe" is a temp file, and its bytes are exactly the auth line plus the user line;
    - `test_send_falls_back_then_unsent`: a world pipe that is missing goes to main; both missing appends to inbox-unsent.jsonl;
    - `test_record_flushes_unsent`: the backlog is sent and the file deleted.
  - `test_rebuildq.py` (inbox.send patched to a list):
    - `test_exec_end_sends_once` for failed, faulted and done; `test_exec_end_notes_runner_gone` when the lock isn't held;
    - `test_run_sends_on_every_return`: nothing left, STOP, raised, already running, STOP refused;
    - `test_dead_job_sent_once`: two ticks give one message;
    - spawn: `test_begun_job_killed_is_not_a_spawn_fault`, `test_crash_before_begin_is_a_fault` (faulted, STOP, one message, .err gone), `test_exec_two_args_still_runs`;
    - `test_quiet_poll_does_not_write`.
  - `test_stalled.py` as revision 2 left it.
- **Done command** (a worker may run it; `worker_allowlist.py` allows it for both runners): `venv\Scripts\python.exe -m unittest trainworld/tools/test_rebuildq.py trainworld/tools/test_stalled.py trainworld/tools/test_inbox.py`, then `node trainworld/checks/gates.mjs --change tooling`.
- **At landing, the orchestrator:**
  1. runs `venv\Scripts\python.exe -m unittest trainworld/tools/ops/test_orch_watchdog.py` (the standby test only);
  2. runs `handoff.py status`, and checks that inbox-world.json names it and that one test send arrives;
  3. tells the trainworld orchestrator to run `handoff.py status` once;
  4. keeps its hand-written watch until the exec processes started before the landing have ended. Their ends use the old code and send nothing; later ends do, even from the old runner, because exec loads the new file;
  5. deletes artifacts/trainworld/rebuildq/runner.cmd, the stale one that logs to runner.log.

## Plan check answers

- VERDICT: simplest. The process that sees an end sends one message to the orchestrator on record. There is no watch, no marks, no starter field and no watchdog change; the only state added is two inbox files.
- Edit time ok: tooling only.
- Derived state: the inbox files copy a session's pipe and token. They are rewritten at every `handoff.py status`, and a stale one fails to open and falls through to the next inbox. That is cheaper than any liveness rule.
- Visible: as asked (nothing).
- Gaps:
  - Between a new orchestrator's claim and its first `handoff.py status`, messages go to the old session, which passes them on (the existing rule).
  - Whether an idle, unloaded app session's pipe still accepts a message is untested. The landing's test send is on a live session only. If it fails, the trainworld inbox and the unsent backlog catch it.
  - A reboot that kills the runner, the exec and the sessions sends nothing. `rebuildq.py status` at the next wakeup shows "its process died".
  - A world run started outside the queue is not covered.
