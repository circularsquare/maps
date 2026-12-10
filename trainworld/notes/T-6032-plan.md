# T-6032 plan: workers are warned 20 minutes before their time limit

Her 12-10: "lets definitely warn 20 minutes before cutting off, and can stop cold 5 minutes after cutting off. cutting off at 120min". Written against master b908726d8 (the runner files are unchanged since 3702288e3). Paths are under `trainworld/tools/` unless they say otherwise. Nothing here was run.

## Simplest model and invariant
- **One small module, `worker_clock.py`, owns the numbers and the phase rule.** `LIMIT_MIN = 120`, `WARN_BEFORE_MIN = 20`, `STOP_AFTER_MIN = 5`, and one function `times(start, limit_min)` giving the epoch seconds of (warning, limit, hard stop). The warning time is `limit - 20` minutes, but never before half the run (the guard `stop_at` has today for a very short `--timeout`). Two texts live there too: `warning(left_min, limit_epoch, note_path)` and `limit_reason(limit_min)` ("your time limit of N min is up").
- **Invariant:** every runner, for one session started at `start` with limit L (its `--timeout`, default `LIMIT_MIN`), lets the worker work until `times()`'s limit; tells it once, at the first safe moment after the warning time, how many minutes are left and to reach a safe stopping point; allows only its notes file and its report from the limit; and ends the run at the hard stop. A resumed session starts its own clock, as today.
- **Why nothing simpler:** the three runners end a session three different ways (the Gemini runner kills an agy process, claude_agent.py kills a `claude -p` process, a tw-builder subagent can only be refused by its PreToolUse hook), so the mechanism stays per runner. What they share today is a copied number each (gemini_agent.py:1135 `default=90`, builder.py:46, tree_guard.py:99's 600 s). One module read by all three is the least that removes the copies. It is a new file because tree_guard.py (run on every Claude worker call) must stay light and imports neither gemini_agent nor builder.
- **What changes in meaning:** today the Gemini and claude_agent working session stops at timeout minus 5 and the notes-only write-up gets up to 8 minutes (`WRAPUP_BEFORE_MIN`, `WRAPUP_MIN`, gemini_agent.py:499-500). Now work stops at the limit and the write-up runs until the hard stop (5 minutes). Today's builder has no hard stop at all: past its limit it may read and write notes forever.

## How each runner delivers the warning (and which is simplest)
- **tw-builder subagents (builder.py hook):** a PreToolUse hook can attach `additionalContext` to an allowed call. That is the simplest: no new process, and tree_guard.py already does it for claude_agent workers. A `say` doesn't exist for builders; a SendMessage from the orchestrator would need the orchestrator to watch the clock.
- **claude_agent.py (fallback runner):** the same hook message, already there (tree_guard.py:96-109). Only its numbers and text change.
- **Gemini (gemini_agent.py):** agy has no hooks. A `say` is read only at a turn end (gemini_agent.py `turn_end`), and agy often works a whole task in one turn (notes/T-5995-plan.md, "nothing interrupts a turn"), so `say` would usually arrive with the report. Writing to agy's stdin mid-turn is untested. The simplest reliable way is the one the write-up already uses: end the working turn and resume the same conversation (`agy --conversation`) with full worker tools and the warning as the next prompt. To avoid killing a running test, the runner ends the turn only when no tool call is in flight: agy marks a tool step `ACTIVE` and later `DONE` or `ERROR`, keyed by `step_index` (seen in agy.log of t6021-20261209-223734). If a tool call is still running at the limit, there is no warning, and the limit's write-up prompt applies as today.

## Changes
- **worker_clock.py (new):** the three constants, `times`, `warning`, `limit_reason`. The warning text, one plain paragraph: about N minutes are left before the time limit (at HH:MM); finish or back out of the step you are on and start nothing new; leave the tree compiling; write your state and what is left in the notes file; then report. At the limit only the notes file and the report are allowed; 5 minutes later the run ends.
- **agy_session.py `Session`:** keep a set of tool `step_index`es seen `ACTIVE` and not yet `DONE`/`ERROR` (in `turn`, next to `_step`), exposed as `busy`. `_step` itself is unchanged.
- **gemini_agent.py**
  - Delete `WRAPUP_BEFORE_MIN`, `WRAPUP_MIN`, `stop_at`, `stop_reason`. `run`: `warn_at, until, deadline = worker_clock.times(t0, a.timeout)`; `deadline` (agy's work deadline and the permissions question's base) is now the hard stop.
  - `run`'s `check`: once past `warn_at`, not yet warned, `sess.conversation` known and `not sess.busy`, it records "warn" and ends the turn; past `until` it records `limit_reason`. The working phase becomes a loop: on a "warn" stop, `say("time warning given")`, close the session, start a new `agy_session.Session` with the same agent, settings, env and `conversation`, and `agy_session.work` it with `worker_clock.warning(...)` plus "carry on in this session and end with your report as the instructions say". Then the existing branches (report, held, limit write-up) follow unchanged.
  - **The restart keeps the run's record (Neon check):** the new session starts with the old one's `steps` and `turns` (`Session.__init__` sets them empty, agy_session.py:206-207), so `summary`'s turns and refusals in the footer and steps.txt (gemini_agent.py:914, :919-922) cover the whole run. Before the next `work`, clear the "warn" from `why`, set the new session's `stop_check = check`, and save its pid as `state["agy_pid"]` (as :851-853 do for the first one). The `finally` closes whichever session is current.
  - The write-up (`agy_session.work(wrap, ...)`) gets the hard stop as its deadline instead of `time.time() + WRAPUP_MIN * 60`; its why is `worker_clock.limit_reason(a.timeout)`.
  - `turn_end`: `stop_reason(until)` becomes `time.time() >= until`.
  - The shared parser's `--timeout` default (`main`, used by claude_agent.py too) and `resume`'s `or 90` read `worker_clock.LIMIT_MIN`. Docstring lines 4, 6, 26 and 32-33 state the new rule without numbers ("warned, then notes and report only, then stopped; worker_clock.py").
- **claude_agent.py `run`:** `warn_at, until, stop = worker_clock.times(t0, a.timeout)`. The env gets `TW_WORKER_WARN_AT` (warning epoch) and `TW_WORKER_DEADLINE` (now the limit epoch, was the timeout). `run_until` and the held-report loop compare with `until` (was `stop_reason`). The write-up's `subprocess.run` timeout is the seconds left to the hard stop (at least 60), and its timeout message uses that. Docstring lines 5, 7 and 24-26 as for gemini_agent.
- **ops/tree_guard.py `main`:** warn when `TW_WORKER_WARN_AT` has passed, `TW_WORKER_DEADLINE` (the limit) has not, and the flag file is absent (was `TW_WORKER_DEADLINE - 600`), with `worker_clock.warning` instead of its own "WRAP-UP WARNING" text. The "not past the limit" part matters (Neon check): claude_agent's write-up keeps `worker_hooks()` (claude_agent.py:310) and the same env (:517), so a worker that was never warned (one long command past 120) would otherwise get the 20-minute warning during its notes-only write-up. The warning's notes path is `trainworld/notes/<TW_WORKER_TASK>.md` (set by `gemini_agent.worker_env`, :480-481), else `trainworld/notes/T-xxxx.md`. `twpaths.WORKER_FLAGS` is unchanged (the flag file still exists).
- **builder.py**
  - Delete `DEFAULT_TIMEOUT` (argparse default and `new`'s state read `worker_clock.LIMIT_MIN`) and replace `_time_limit_min` with one helper giving the phase of the current session from `_session_start` and `worker_clock.times`: work, warn, wrap-up, stop.
  - `judge`, after `bound_run`, before the reads' early allow:
    - **stop:** `SubagentHandback` allowed; every other call, reads included, denied with "the run's hard stop has passed: call SubagentHandback now with what you have", and the hook output also carries `"continue": false` with that as `stopReason`. If the harness ignores `continue` for a subagent, the deny alone still leaves it nothing but the handback.
    - **wrap-up:** today's rule (reads, the notes file, handback), with `worker_clock.limit_reason`.
    - **warn:** the first call of the session in this phase is decided as usual and its output gets `additionalContext` = `worker_clock.warning(...)`; `write_log` adds a "time warning" line, which is how later calls (and a resumed session, through `_session_lines`) know it was given.
  - `_out` takes the extra context and the stop flag as parameters with defaults (none, false), so the 3-tuple verdicts `hook` builds itself (the could-not-read and could-not-check denies, builder.py:350, :358) still unpack into `_out(*verdict)` (:364). `additionalContext` goes inside `hookSpecificOutput`, as tree_guard.py:107 does; `"continue": false` and `"stopReason"` go at the top level of the hook JSON, beside `hookSpecificOutput` (Neon check). Docstring lines 6 and 23-24.
- **docs/orchestrator.md:110:** "only the time limit (then the notes-only write-up)" becomes "only the time limit (a warning first, then notes and report only, then the run ends; numbers in tools/worker_clock.py)".

## Readers, from a search
- **`WRAPUP_BEFORE_MIN` / `WRAPUP_MIN` / `stop_at` / `stop_reason`:** gemini_agent.py:499-500, :571-579, :745, :839, :849, :876; claude_agent.py:334, :483, :505, :519, :526; test_claude_agent.py:162-163; test_gemini_agent.py:180-196 (a fake `stop_check`, unaffected). Owner after: worker_clock.py.
- **`DEFAULT_TIMEOUT` / `_time_limit_min`:** builder.py:46, :243-252, :296-305, :393, :421; test_builder.py:202, :278-319. Owner after: worker_clock.py.
- **The 90 default:** gemini_agent.py:1135 (parser for both runners), :1061 (resume fallback); usage lines gemini_agent.py:4, :6; claude_agent.py:5, :7; builder.py:6, :23. Owner after: worker_clock.py.
- **`TW_WORKER_DEADLINE` / `TW_WORKER_WARNED` / warned.flag:** claude_agent.py:481-482; ops/tree_guard.py:97-107; gemini_agent.py:543 (`set_aside` clears the flag on resume); twpaths.py:33, :218. Owner: claude_agent.py sets, tree_guard.py reads.
- **`wrapup_prompt`:** gemini_agent.py:776 (owner), read at :876, claude_agent.py:517, builder.py:305. Unchanged; only its `why` changes.
- **Not this rule, left alone:** agent_cargo.py:949 `RERUN_WINDOW_MIN = 90` (how old a failing test streak may be; runs are already told apart by `TW_WORKER_RUN`); question.py:23-24 (`END_BEFORE_S` now counts back from the limit, as intended); `open_game`'s `--idle` (gemini_agent.py:369, idle minutes). No board or watch code reads the 90: board/*.py, tasks.py and agent_watch.py have no time-limit reader (agent_watch.py:251 keys on "The runner has stopped your work", which stays).
- **Docs with the number:** trainworld/CLAUDE.md and docs/ state no worker limit except docs/orchestrator.md:110 (no number) and docs/orchestrator-ref.md:31 ("two 90-minute runs", below).

## Deletes
- gemini_agent.py `WRAPUP_BEFORE_MIN`, `WRAPUP_MIN`, `stop_at`, `stop_reason`; the `default=90` and `or 90`.
- builder.py `DEFAULT_TIMEOUT`, `_time_limit_min`.
- tree_guard.py's 600-second lead and its "WRAP-UP WARNING" text.
- test_claude_agent.py's `stop_reason` asserts (:162-163), replaced by the `times` asserts below.

## What the player will see
Nothing; this is tooling. The orchestrator sees worker runs last up to 125 minutes instead of about 93, a "time warning given" line in a Gemini run's runner.txt and a builder's guard.log, and fewer runs cut off mid-step. Anita sees fewer "stopped (time limit)" reports.

## Edit time and derived state
- **Edit time:** not game code. The builder hook already reads guard.log for `_session_start` on each call; the warning check reuses those lines. tree_guard.py compares one env value. The Gemini runner's 5-second check adds a set lookup.
- **Derived state:** "warned" is kept once per session: in memory in the Gemini runner (one process per session), warned.flag for claude_agent (cleared by `set_aside` on resume, as today), and the guard.log line for builders (sessions already split at a handback there).

## Production files
- New: tools/worker_clock.py.
- Changed: tools/gemini_agent.py, tools/agy_session.py, tools/claude_agent.py, tools/builder.py, tools/ops/tree_guard.py, docs/orchestrator.md.
- Tests: tools/test_builder.py, tools/test_gemini_agent.py, tools/test_claude_agent.py, tools/test_worker_allowlist.py.
- Overlap: T-6015 also edits one sentence of docs/orchestrator.md (another section); land in either order.

## Tests (what each must show)
- **test_builder.py**, extending `test_time_limit_enforces_wrapup_and_resets_after_handback` (:278) and its 30-minute state: `worker_clock.times` puts the warning at 15 minutes for 30 (half the run) and at 100/120/125 for 120. At 14 min no context; the first call at 16 min is allowed with the warning as `additionalContext` and one "time warning" line in guard.log; the next call has none. At 31 min today's wrap-up asserts hold. At 36 min Read and a notes edit are denied, the output carries `continue: false`, and SubagentHandback is allowed. After a handback the next session is warned again. :202 reads `worker_clock.LIMIT_MIN`.
- **test_gemini_agent.py:** a `Session` fed step_update lines (tool `ACTIVE` then `DONE` for one step_index) is `busy` between them only. `run`'s warning resume is not unit-tested (it is the write-up's resume path); the orchestrator's first Neon run past 100 minutes is the live check: runner.txt shows "time warning given" and agy.log a second `start` with the same conversation.
- **test_worker_allowlist.py**, beside the tree_guard tests (:446-490): `tree_guard.py --worker` with `TW_WORKER_WARN_AT` in the past and a fresh flag path prints `additionalContext` containing the shared warning once; a second call prints nothing; with `TW_WORKER_DEADLINE` also past (the write-up) and a fresh flag, it prints nothing.
- **test_builder.py**, also: a hook call whose stdin is not JSON still gets a plain deny (the 3-tuple path through `_out`), and the stop-phase output has `continue` and `stopReason` at the top level.
- **test_gemini_agent.py**, also: no unit test of the restart itself; the live check above shows steps.txt holding the tool calls from before the warning.
- **test_claude_agent.py:** :152-163 drop the `stop_reason` asserts.

## Done command
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_builder.py trainworld/tools/test_gemini_agent.py trainworld/tools/test_claude_agent.py trainworld/tools/test_worker_allowlist.py`
- `node trainworld/checks/gates.mjs --change tooling`
- Fixtures: test_builder.py's run and tree set-up (`self.run`, `self.tree`, `self.call`, `self.decision`); test_worker_allowlist.py's tree_guard subprocess helper (:450).
- Budget: tooling; no game, no Rust, no benchmarks.

## For the orchestrator (not the worker's files)
- **docs/orchestrator-ref.md:31** sizes tasks as "Over about 150 minutes (two 90-minute runs)", and the planner brief (artifacts/trainworld/scratch/orchestrator/planner-brief.md) says "one worker run of at most about 90 minutes". Both are task-sizing calls: suggest "a worker run of at most about 100 minutes (warned at 100, stopped at 120)" and "Over about 200 minutes (two runs)", or keep them; the worker doesn't edit them.
- **DECISIONS.md:** one line: her 12-10 numbers; one module; Gemini warned by ending the turn at a quiet moment and resuming the conversation, since `say` waits for a turn end.
- **Files under maps/.claude (for the settings changer session): none.** .claude/agents/tw-builder.md states no minutes (its hook `timeout: 120` is seconds per call), and no skill or command in .claude passes `--timeout`.

## Estimate
- Similar finished tooling: T-5985 (builder time limit, +74/-10) 27 min launch to landing; T-5995 (Neon `say`, +114/-16) 19 min (launches.jsonl and landings.jsonl, 12-09).
- This is about +170/-60 across six files and four tests: **about 45-55 min**, one run. Builder: **Gemini Neon** (all commands above are in its allowlist).

## Neon's check, folded in (notes/T-6032-check.md)
1. **Gemini restart dropped `steps` and `turns`:** right. The new session carries them, and `why`, `stop_check` and `agy_pid` are reset (Changes, gemini_agent.py).
2. **tree_guard warned during claude_agent's write-up:** right. It warns only before the limit, and names the task's notes file (Changes, tree_guard.py).
3. **builder.py `_out` shape:** right. The new parameters have defaults, and `continue`/`stopReason` sit at the top level (Changes, builder.py).

edit time ok
derived state: the "warned" mark, kept per session in each runner's existing place
visible: nothing for players; runs up to 125 min with a warning at 100
gaps: Gemini gets no warning when a single tool call runs from before 100 to past 120 (the limit's write-up still applies); whether `continue: false` ends a subagent is unconfirmed, and the deny-all-but-handback holds either way
VERDICT: simplest
