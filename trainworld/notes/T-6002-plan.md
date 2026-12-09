# T-6002 plan: every queue end wakes the session responsible for it

## What the player will see

Nothing. This changes the rebuild queue's tooling and the world-data orchestrator's rules only.

## Simplest model: every end is one record in state.json; one watch reads it

- **The invariant.** Every end inside the queue is one record in `data/work/rebuildq/state.json`, with `ended` and `by` (the session that started the runner). That covers a job's end of any kind (done, failed, faulted, not frozen), a job process gone while marked running, and the runner's own end (nothing left, STOP, an exception, or its process gone). `rebuildq.py watch` reads only that file (through `snapshot()`), and nothing else records an end.
- Today the ends are scattered. A job's end is in state.json and its log's `rebuildq end` line. A fault also writes STOP. A runner exception goes only to runner-stdout.log. A killed runner leaves no record at all. A dead job process is derived on read and written only by the runner's `tick`, so nothing writes it once the runner is gone. A refused freeze also sends a `tell.py` message to the board, which only the trainworld orchestrator reads.
- **Starter.** `rebuildq.py start --by <session id> [--why W]` is the one way to start the runner. It runs in the foreground of the background shell:
  - It refuses at once if a runner holds `rebuildq-runner`, saying whose it is. A STOP file gets the `retry()` check (`--why`), then STOP is cleared.
  - It writes `data/work/rebuildq/run.cmd`, which runs `rebuildq.py run --by <id>` with its output going to `data/work/rebuildq/runner-stdout.log`, and starts it through `tools/country/start_hidden.ps1 -NoChildren`. A WMI start passes on no environment, so `--by` goes in the argv.
  - It takes `since = stamp()` before it writes run.cmd (check gap 3), so an end in the startup seconds is still newer than since.
  - It waits up to 15 s for the runner lock: "runner pid N started", or "did not start" plus the log's last lines.
  - Then it carries on as `watch --me <id> --since <that stamp>`. Starting the runner arms the watch, so the first arming can't be forgotten.
- **Session ids.** `--by` and `--me` take the session UUID: the first token after `Orchestrator: session `, as orch_watchdog.py:471 reads it. Both refuse anything that isn't a UUID, such as the app's `local_...` id, and the error names where the UUID is.
- `run` refuses without `--by`, and the error names `start`. It writes `state["runner"] = {by, pid, started}` and, in a `finally`, `ended` with why: "nothing left to start", "stopped: <STOP text>" or "raised: <exception>". `tick(by)` passes `--by` to `exec <id> --by <id>`, and `exec_job`'s `begin()` stores `by` on the job record. A hand `tick` has no `by`, so the fallback owner applies.
- **Spawn faults (check gap 2).** `tick` sends exec's stderr to `data/work/rebuildq/exec-<id>.err`, not DEVNULL, and `run` keeps each Popen handle.
  - At the next tick, a handle that exited non-zero with no state record carrying its pid becomes `{status: "faulted", why: "exec crashed before it started: <last stderr line>", ended, by}`, and STOP is written.
  - This is the same as any other run fault (T-5708): the job stays ready and the queue stops instead of retrying every minute.
  - "no cores" and "packs lock taken meanwhile" exit 0, so they stay quiet waits.
- **Dead processes, one writer rule.** `mark_dead(st)` moves to module level and also covers the runner record: a running job or a runner whose pid is gone gets `ended` and "its process died" (or "the runner's process died"). It runs under the state lock from both `tick` and each watch poll, so the death is written once, and a re-armed watch doesn't fire on it again.
- **Owner (her fallback order).** `owner(by)` is `by` when `by` is on the Orchestrator line of `notes/handoff.md` or `notes/handoff-world.md`. Otherwise it is the world-data orchestrator, else the trainworld one. Being on an Orchestrator line counts as live, because `orch_watchdog.py` replaces a stalled session on that line within its hourly runs. That needs one change (check gap 1).
  - Today the watchdog flags a world orchestrator only when board agents on world lines are listed, so a dead one waiting on a queue job alone stays on the line forever.
  - Fix: each watch records `state["watches"][<me>] = pid` under the lock when it arms. `rebuildq.unwatched(sid)` is true when the queue is live (runner lock held or a job running) and no live watch pid is recorded for `sid`.
  - orch_watchdog's world check becomes `(agents or rebuildq.unwatched(sid)) and quiet >= QUIET_MIN`.
  - A live orchestrator that is armed may sit quiet through a 15-hour job. One that is quiet and unarmed for 60 minutes gets a successor, so the "keep it armed" rule is checked rather than only written.
  - A dead session whose watch outlived it fires once into nothing. It is then unarmed, so the successor comes within about 1-2 hours.
  - The line is read by a new `next_orchestrator.orchestrator_session(role, tw)`. It is the ROLES owner, imported lazily, and takes its root from `paths().TW` so tests get their temp root.
- **The watch.** `rebuildq.py watch --me <session id> [--since <stamp>]` (default since: its own start) polls every `TICK_S`:
  1. `change_state(mark_dead)`.
  2. Each record with `ended > since` whose `owner(by) == me` becomes one line. If there are any, it prints them all and exits 0.
  3. If there are none and the queue isn't live (no runner lock, no running job), it prints "queue idle: runner ended <when>: <why>" and exits 0.
  - Event line: `queue: <id> (<task>) <status>: <reason> | log <path> | started by <sid8> (you / yours as world-data orchestrator: <sid8> is no orchestrator now)`.
  - The last line is the re-arm command with `--since <newest ended printed>`, or "queue idle: nothing to re-arm".
  - The reason is `rec["why"]` for faulted, not frozen, a dead process and every runner record (the runner record has no log). Only a `failed` job with a log uses `log_reason(log)`, which is stalled.py's `plain_reason` moved into rebuildq.py, with `EXIT_RE`. stalled.py imports it.
- **status shows the runner record (check gap 4).** `rebuildq.py status` prints `runner: running since <t>, started by <sid8>`, or `runner: not running; last ended <t> (started by <sid8>): <why>`. `--json` adds `"runner_record"` beside the existing `"runner"` boolean, which board/build.py reads. So a successor's first `status` shows a runner exception, death or STOP from the handover gap.
- **Why nothing better exists.** A Python process can't message a session; what wakes one is a background command exiting. `tell.py` lands on the board, which the trainworld orchestrator reads at its own wakeups. `stalled.py` runs only at wakeups, and `orch_watchdog.py` runs hourly and only for stalled sessions. So the watch carries "at once". Neither tool carries the fallback; the watchdog only gets the unwatched-queue condition so that the world Orchestrator line stays live.

**Readers and writers of a queue end** (grep: rebuildq, state.json, STOP, runner-stdout, queue_lines, tell_not_frozen, Orchestrator:):

| Reader / writer | Reads or writes | Fate |
|---|---|---|
| `tools/rebuildq.py` `exec_job` `end()`, job log END line, `ended_from_logs` | state.json, plus each log as backup for a lost state | stays. `by` is added to the record; a lost state loses only `state["runner"]` (no live runner then reads as idle) |
| `rebuildq.py` `tick` `mark_dead` (inline) | dead job pids, only while the runner lives | moves to module level, covers the runner record, and the watch calls it too |
| `rebuildq.py` `run` / runner-stdout.log | progress lines; an exception only here | `run` writes its end to state; the log stays for progress only |
| `rebuildq.py` `tell_not_frozen` (tell.py to the board) | a refused freeze | **deleted**: a `not frozen` end is a watch event |
| `tools/stalled.py` `queue_lines`, `watch_lines`, `tell_new`, `end_reason` | the queue's failures, for board/watch.py | **deleted**: no caller since board/watch.py dropped them ("world data's, so the watch prints neither") |
| `stalled.py` `items`, `job_reason`, `tries`, `lines` | her stalled asks, at each wakeup | stay; `plain_reason` becomes `rebuildq.log_reason` |
| `stalled.py` `STOP_H` (line 27); docstring lines 2-3 ("board/watch.py prints a stalled: line") and 13 (the "queue:" line) | dead once `queue_lines` and `watch_lines` go | **deleted**, and the docstring says only what `lines()` prints |
| `rebuildq.py` `status` (line 605) | the runner lock only | adds `state["runner"]` (check gap 4) |
| `orch_watchdog.py:504-507` world quiet check | board agents on world lines | also `rebuildq.unwatched(sid)` (check gap 1) |
| `test_rebuildq.py:154` `test_unchanged_fault_keeps_the_queue_stopped_without_a_why` | `rebuildq.run()` with no `by` | passes `by=<uuid>`, so it still exercises the unchanged-fault guard |
| `pipeline/osm_sweep.py:118` | `state.json["jobs"]` | unaffected: the new key is `runner`, beside `jobs` |
| `board/build.py:216` | `status --json` | unaffected |
| `orch_watchdog.py:471`, `.claude/hooks/orchestrator.py:453` | their own regexes for the Orchestrator line | stay; named in the report as copies of the new helper for the code health fold |
| docs/orchestrator-world.md Runs, lines 58-64 (the hand-written watch on the job log and runner-stdout.log, re-armed by hand) and lines 72-73 (".cmd through start_hidden.ps1") | the rule | **replaced** by a 4-line rule: start only with `start --by <your session id>` in the background; after each wake run the printed re-arm line; on taking over with the queue live, run `watch --me <your id>`; whose failure it is when the starter is gone (her words kept) |
| docs/world-run.md:377 "and sends a `tell.py` message" | the not-frozen path | cut |
| docs/orchestrator.md:158 | world data owns queue failures | one clause added: with no world Orchestrator line, the trainworld orchestrator arms `watch --me <its id>` |

Dead at landing (the orchestrator's, not the builder's): `artifacts/trainworld/rebuildq/runner.cmd` and `artifacts/trainworld/scratch/orchestrator/rebuildq-run.cmd`, which are hand-written runners; the hand-written watch named in handoff-world.md "Her words" 12-09 ~15:40; T-6002's mention in orchestrator-world.md line 62.

Out of scope: a `world_run.py` started outside the queue, which the old rule also named. Queue jobs are the supported way to run one; file that separately if it still happens.

## One landing, about 80-95 min (was 60-75 before the check; Sonnet is still enough)

Tooling's median is 12 min (`agent_tokens.py stats`, n=113). This one is bigger:
- about 120 lines added to rebuildq.py: the runner record, spawn faults, `unwatched` and the status line;
- about 70 deleted from stalled.py and its tests, and about 15 from `tell_not_frozen`;
- 4 lines in orch_watchdog.py;
- 9 new tests and 4 doc edits.

That is still well under 150 minutes, so it stays one landing.

## Files, tests, done

- `--files`: trainworld/tools/rebuildq.py, trainworld/tools/stalled.py, trainworld/tools/test_rebuildq.py, trainworld/tools/test_stalled.py, trainworld/tools/ops/next_orchestrator.py, trainworld/tools/ops/orch_watchdog.py, trainworld/tools/ops/test_orch_watchdog.py, trainworld/docs/orchestrator-world.md, trainworld/docs/orchestrator.md, trainworld/docs/world-run.md.
- Tests: a new `Watch` class in `test_rebuildq.py`, on testroot, with `handoff.md` naming T and `handoff-world.md` naming W:
  - owner: `by=W` fires for W and not T; `by=X` (on no line) fires for W only; with no world line, `by=X` fires for T;
  - a running record with a dead pid is written once as "its process died", and a re-arm with the printed `--since` stays quiet;
  - a runner record with a dead pid and no `ended` gives "the runner's process died";
  - `run` writes `stopped: <text>` on STOP and `raised: X` when `tick` raises (monkeypatched); `run` without `--by` is refused, naming `start`;
  - `tick` passes `--by` into the exec argv (Popen captured);
  - `start` writes run.cmd with `--by` and the log path, and reports "did not start" when the lock never comes (subprocess.run captured; nothing real is spawned). An end stamped between since and the lock is still printed by the watch it becomes;
  - a `local_...` id is refused by `--by` and `--me`;
  - spawn fault: a stub handle with `poll()` 1, a pid with no record and an .err file gives one faulted record with the stderr line, plus STOP. A stub with `poll()` 0 gives nothing;
  - `unwatched(sid)`: true with a live runner and no watch pid, false once a live watch pid is recorded, false with an idle queue;
  - `status` prints the runner record's `by` and `why`;
  - `test_rebuildq.py:154` passes `by`.
  - `test_stalled.py`: the `QueueLines` class and the `watch_lines` test go with the deleted code.
  - `tools/ops/test_orch_watchdog.py`: copy `test_the_app_run_takes_over_a_quiet_world_orchestrator_in_the_world_role` with no board agents and `rebuildq.unwatched` patched to True: stalled. Patched to False: "ok".
- Done command, which a worker may run (`worker_allowlist.py`: allowed for both runners):
  - `venv\Scripts\python.exe -m unittest trainworld/tools/test_rebuildq.py trainworld/tools/test_stalled.py`
  - then `node trainworld/checks/gates.mjs --change tooling`.
- Refused to workers, so these are the orchestrator's at landing:
  - `venv\Scripts\python.exe -m unittest trainworld/tools/ops/test_orch_watchdog.py` (tools/ops is refused; checked with `worker_allowlist.py`). The builder writes the test and the orchestrator runs it before committing;
  - `rebuildq.py watch`, `start` and `run` (rebuildq.py is an orchestrator tool).
- At landing the orchestrator:
  1. ends its hand-written watch;
  2. once the runner has ended, starts it again only with `start --by <its id>` (no restart mid-job is needed: a runner started before this has no `by`, so its ends go to the world-data orchestrator);
  3. deletes the two hand-written .cmd files.

## Plan check answers (draft for the reviewer)

- VERDICT: simplest. One record per end, in the file the queue already owns. One watch reads it, and two dead readers and a second notice path go.
- Edit time ok: tooling only.
- Derived state: none new. A dead pid is turned into a stored end once, under the lock, instead of being derived on every read.
- Visible: as asked (nothing).
- Gaps:
  - A successor sees ends from before its takeover through `rebuildq.py status` at its first wakeup (the existing rule), which now shows the runner record too, not through its watch.
  - On a re-arm, two ends inside the same second across two polls could miss the second (`--since` is exclusive). Jobs end hours apart, so this is accepted. The startup window is closed by taking since before the launch.
  - The trainworld orchestrator's own watchdog check gets no unwatched-queue condition. Its fallback applies only while there is no world Orchestrator line at all.
  - A world run started outside the queue is not covered.

Neon check 1 (notes/T-6002-check.md, PASS WITH FIXES): all its gaps are taken above. Those are the `test_rebuildq.py:154` update, the watchdog's unwatched-queue condition, spawn faults, since taken before the launch, the runner record in `status`, UUID-only ids, `rec["why"]` kept for faulted, not frozen and dead ends, and the dead `STOP_H` and docstrings in stalled.py.
