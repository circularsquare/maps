# T-6037 plan: world runs message their own trouble

Invariant: the process that sees a world-run event sends one message for it, at that moment, through `inbox.send`
(T-6002's only sender). No timed look by the orchestrator exists to catch a fault. Per run: at most one "first row
short" message, one per step at its hour, and one for its end. Per move of master's game json: one "8800 rebuild owed".

## What the player will see
Nothing. Tooling and the world orchestrators' rules only.

## Events, sender, recipient
| Event | Sent by | To (inbox.send order) |
|---|---|---|
| first row of a run that parks or fails (later ones are counted in the end message) | the runner (world_run.py parent) | world, else main, else unsent backlog |
| a step still running at `STEP_ALARM_S` (3600 s) | the runner, from `Run.step`'s existing wait loop | world, else main |
| a run's or join's end, every kind: done, not done, refused (SystemExit text), run fault, crash | the runner, once, around `go()` / `join_only()` | world, else main; skipped when `REBUILDQ_JOB` is set (rebuildq's exec already sends that end) |
| a sync that moved master's game json | `run_commit._sync`, right after its `update-ref` succeeds | main, else world |
- With no orchestrator recorded, `inbox.send` already falls through to the other role, then to `inbox-unsent.jsonl`,
  flushed by the next `handoff.py status`. Nothing new.
- Scratch runs (`--root`) send nothing: a worker's own test, and the worker hears its command end. A worker run or a
  unit test cannot reach a live inbox anyway: `twpaths` refuses the main tree there and `send` swallows it to stderr.
- Every line starts `[world_run, automatic] batch <b>` (plus `rq <job>` inside the queue) or `[run_commit, automatic]`,
  one line, reason clipped to 300 chars like rebuildq's `_clip_reason`; orchestrator.md:90's "never her word" covers it.

## The step-hour alarm (no poll of the orchestrator's own)
- One hour, as her 12-10 rule says. No reason to differ: 6 of 3608 steps in the queue logs passed an hour (two
  intercity solves at about 72 min), so it rarely fires, and it fires before every `STEP_LIMIT_S` kill that is over an hour.
- Parent: `Run.step` already wakes every 2-30 s to watch the log; once `now - t0 >= STEP_ALARM_S` it sends one
  message: step, args (clipped), minutes, log path, "stack dumped into the log at the hour". Steps under 3600 s limits
  are killed first and show up as a short row instead.
- Child: `quiet_watch`'s thread calls `faulthandler.dump_traceback(all_threads=True)` into the log once at
  `STEP_ALARM_S` from the step's start. The 20 min `QUIET_S` dumps stay (a silent step has a C-timer dump even if C
  code holds the GIL). py-spy and psutil are not installed (venv Python 3.9.1), and Windows has no
  `faulthandler.register`, so the step dumps itself; nothing new to install.
- Not covered: waits inside the runner that are not steps (the packs lock behind another run, `build_everyday`'s
  cargo build), and a runner killed outright. The 5 minute look and each wakeup's `world_run.py status` remain for those.

## Files and functions (pipeline/ only; nothing in sim/ or app/)
- `pipeline/world_run.py`: `STEP_ALARM_S = 3600` beside `QUIET_S`; `quiet_watch` (the one-off dump); `Run.step` (the
  message); `Run.tell(text)` (prefix, clip, skip when scratch, `inbox.send`); `Run.short_row(cid, word, reason)`,
  which `park` and `fail_row` both call in place of their own print lines (one place, so no second flag);
  `Run.tell_end(code)`, called from a `try/finally` in `__main__` around `run` and `join` only, reading `self.report`
  for shipped/parked/failed counts and the report path. Readers: rebuildq's `log_reason` and `FAULT` read the same
  printed lines, which stay word for word.
- `pipeline/run_commit.py`: one `inbox.send` in `_sync` after a good `update-ref` ("master's game json moved to <sha>
  (<label>): 8800 rebuild owed"). Covers world_run's freeze sync, rebuildq's `finish_data` and hand `run_commit.py
  sync`. A second sync finds nothing to sync and sends nothing. `tools/` is already on the path through `shared_lock`.
- No change to `inbox.py` or `rebuildq.py`.

## Tests (only where the path never runs in a short check)
- `test_run_done.py`: `tell_end` sends once for done, not done, a refusal and a crash; none with `REBUILDQ_JOB` set.
- `test_run_no_park.py` (or beside it): a park then a fail send one "first row short" message.
- `test_freeze_app.py`'s mocked-Popen pattern: a step whose clock passes `STEP_ALARM_S` sends once over many polls.
- `test_freeze_carry.py`'s sync test: one message naming the new sha; a repeat sync none.
- Done: `venv\Scripts\python.exe -m unittest` on those four, then `node trainworld/checks/gates.mjs --change tooling`.

## Docs, and the rules that go
- orchestrator-world.md Runs: "Look at every run about 5 minutes, 1 hour and 3 hours in" becomes one look about 5
  minutes in (it started what you meant); the 1 h and 3 h looks go. The hour rule stays, now set off by the message.
  "Every end inside the queue reaches..." becomes every world-run end and its first short row; "The timed looks are
  for progress, not for catching a fault" goes. Any hand-written watch on a run's log goes.
- orchestrator-world.md:20: "and so is ... 8800 rebuild (a hand-over line naming the synced commit)" goes; the sync
  messages trainworld. orchestrator-ref.md "Rebuild 8800": a `[run_commit, automatic]` message is a rebuild cue.
- world-run.md:182-185 and world_run.py's top docstring: one clause for the hour dump and the three messages.
- Kept, against the Fable's list: adding-a-country.md:252's `waitany.ps1` wait. That is a worker waiting on its own
  process; the run messages go to the orchestrator.

## Landing
Lands only when no queue job and no world run is live (`rebuildq.py status`, `world_run.py status` locks): each step
loads world_run.py fresh, and a runner mid-run would mix old and new code. About 60 min of one agent.
