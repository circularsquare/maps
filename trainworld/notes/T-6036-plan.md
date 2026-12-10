# T-6036 plan: worker reports, spinning tests and timeouts come as messages

Written against master 7a18c03f1, after T-6034 (632a4f314) and T-6032 (4648d6327). Paths are under `trainworld/`.
Sources: Fable cases 1, 4, 5 (artifacts/trainworld/review/instant-messaging-fable-2026-12-09.md), item A of
artifacts/trainworld/review/messaging-unfiled-2026-12-10.md. Nothing was run. Revised after Neon's check
(notes/T-6036-check.md item 5 and its timeout and worker-access notes, all folded in).

## Simplest model and invariant
- **The process that sees the event sends one message, through `inbox.send`, to the role `actions.owner` gives the
  task** (T-6002's send, T-6034's owner lookup; no second route). Three events, four senders:
  - **A report is filed** by a runner (gemini_agent.py and claude_agent.py `run`, at their end; the status there is
    done, failed or timeout) or by the SubagentStop hook (reports.py) for an agent of a session that is no longer a
    live orchestrator. All call one `Box.announce(rec, status)`.
  - **A test filter reaches the rerun counts** (RERUN_SOFT 3, RERUN_HARD 6): relayed from the tree's runs log by the
    one helper `pump_spinning`, called where each kind of worker is already looked at every few seconds: the Gemini
    runner's `check()`, the Claude runner's `run_until` loop, and builder.py's hook on each builder call.
  - **A load check fails or can't run**: load-invariants.mjs calls a new `inbox.py send --role main` in place of
    `tell.py send`.
- **Invariant:** every report filed by something other than a live orchestrator's own agent, every filter reaching 3
  or the refusal at 6 within one worker run, and every failed or inconclusive load check, is sent once at that moment
  to the owning role (the other role as fallback, then the unsent backlog, as inbox.send does today). Messages carry
  an automatic tag (`[report, automatic]`, `[spinning, automatic]`, `[load-invariants, automatic]`), ids and counts,
  and no worker-written text except a test filter clipped to 80 characters.
- **A timeout is the report message with status `timeout`.** The run reports about STOP_AFTER_MIN (5) after its
  limit (worker_clock.py), and resuming or diagnosing needs that report, so a separate message at the limit would be a
  second turn with nothing to act on yet. Known edges (check item 5), none worth a second message:
  - The detached runners' `finally` cleanup (closing the session, `close_game`, `release_cores` up to 60 s) runs after
    the deadline, so the message can come 5-6 minutes after the limit.
  - A Gemini run that never got a conversation id before its limit falls into the "Stopped without a report" branch
    and is sent as `failed`; the message still goes, and its report says why.
  - A tw-builder's limit is enforced only at its next tool call, so a long Bash command can overrun it. Its report
    reaches the live orchestrator directly (announce skips it); from a previous session the hook sends it as
    `reported`, since a subagent's stop carries no status.
  - A runner killed before its `finally` sends nothing; that absence is T-6038's quiet line.
- **Why nothing simpler works:**
  - *agent_cargo.py sends itself at the third run.* It runs inside the worker's process, from the worker's own tree
    copy, which the worker can edit; it would read the pipe token, which T-6002 and T-6014 keep from workers
    (T-6014-plan "Why nothing simpler"). The runner or hook relays from the runs log, as T-6014's question pump does.
  - *`Box.write` announces every new file.* Then `sweep`, `stop` and `reports.py add`, which the orchestrator runs
    itself, would message it about its own act, and every test that writes a report would send. Three event sites
    calling one method is smaller than three opt-outs.
  - *Keep the watch for reports and spinning.* It reaches only a session with a Monitor armed, and world data runs none.
  - *Keep tell.py and add a message.* The header says the call was meant to tell the orchestrator
    (load-invariants.mjs:11); the board feed is orchestrator-to-Anita, so one channel is right.

## Changes
- **board/actions.py:** `task_roles(root, task)` returns `(owner, other)`: `owner({"task": tid}, *owner_context(root))`
  for each comma-separated id, world if any is world (the multi-task rule `gemini_agent.task_pool` uses). The
  Announcer's inline role pairs use it too.
- **tools/inbox.py:**
  - `live_sessions(tw)`: the session ids on both roles' Orchestrator lines (next_orchestrator.orchestrator_session).
  - A `send --role main|world <text>` command line: `send(text, roles=(role, other))`, prints the role reached or
    "backlog". Already on the workers' refused list (worker_allowlist.py:72). No `--tw` flag: it always uses
    `twpaths.main()`, so a worker that runs `load-invariants.mjs run --record` gets `twpaths.Refused` (its child
    inherits TW_WORKER_RUN) before any inbox file is opened.
- **tools/reports.py:**
  - `Box.announce(rec, status=None)`: skips a rec whose session matches a live session (prefix rule of
    `Box.accepts`); else sends `[report, automatic] <name> (<task>) <status or "reported">: <id> |
    venv\Scripts\python.exe trainworld/tools/reports.py show <id>` with roles from `task_roles(self.root, task)`.
    Never raises (inbox.send's own rule).
  - `main()` hook: `box.announce(rec)` only when `box.write(rec)` returns True.
  - `Box.add` docstring: the session decides whether announce skips, not the watch.
- **tools/gemini_agent.py:**
  - `pump_spinning(run_dir, tree, name, task)`: reads the tree's `agent_cargo.runs_log`, `streaks(entries,
    run=run_dir.name)`, keeps filters at RERUN_SOFT or more; tags `filter, soft|hard`; sends each tag not in
    `run_dir/spinning-told.json`, then stores the current tags (a pass or a new run drops a tag, as `told` did).
    Text: today's `spinning:` line with the tag in front, filter clipped. Roles from
    `task_roles(twpaths.main(), task)`, never the module's `TW` (gemini_agent.py:102, the checkout), so a
    `testroot.make()` test reads its own TASKS.md.
  - `run`: `check()` calls it in the 2-second slot beside `pump_question`. At the end, the report's Box is built on
    `twpaths.main()` (:936 uses `TW` today; claude_agent.py:553 already uses `twpaths.main()`), then
    `announce(rec, status)`. `stop_runs` (:1097) sends nothing.
  - `Box.announce` uses `self.root` for both `inbox.live_sessions` and `inbox.send(..., tw=self.root)`, so
    `reports.py --root` tests stay in their root.
- **tools/claude_agent.py:** `run_until` takes a `tick` called on each 5-second wait; `run` passes `pump_spinning`
  for its run and tree, and announces after the add (:553) with its status.
- **tools/builder.py `judge`:** once `bound_run` succeeds, `pump_spinning(run, tree, state name, state task)` inside
  its own try/except: it never changes or blocks a verdict (the hook fails closed for builders).
- **tools/tasks.py:** `spinning` goes (its only reader was watch.py:225).
- **board/watch.py:** `agent_reports`, `told_file`, `load_told`, `spinning_lines` and its `agent_checks` entry go.
  The 10-second slot keeps only the handover stop (`box.current()` against `session`, the test `agent_reports` made).
  Docstring paragraphs on reports and spinning go; `--session` still registers for the reports hook.
- **checks/load-invariants.mjs:** the `tell.py send` spawn (:200) becomes `inbox.py send --role main` with
  `[load-invariants, automatic] <title> on 8800 build <sha>: <problems, clipped 300> | log <path>`; header :11 too.
- **Docs:** orchestrator.md:106 says `[spinning, automatic]` message, not `spinning:`; orchestrator-ref.md:51 adds one
  sentence (a report from a detached worker or another session's agent arrives as `[report, automatic]` with its id),
  :165 names the load-invariants message; orchestrator-world.md:29 drops "and reports" (they arrive directly).

## Readers, from a search (owner in brackets)
- `watch.agent_reports`, `told_file`, `load_told` [board/watch.py]: watch.py:70, :85-86, :89, :100, :462, :504. No tests.
- `watch.spinning_lines` [board/watch.py]: watch.py:214, :467; board/test_watch.py:129-137; tools/test_builder.py:278-280;
  tools/test_worker_allowlist.py:694-708.
- `tasks.spinning` [tools/tasks.py]: tasks.py:1244; watch.py:225.
- `agent_cargo.streaks`, `runs_log`, `read_runs`, `RERUN_SOFT/HARD` [tools/agent_cargo.py, unchanged]: agent_cargo.py:947-1012;
  tasks.py:1249-1251; watch.py:226; test_watch.py:111-136.
- `reports.Box.add` [tools/reports.py]: gemini_agent.py:936, :1097; claude_agent.py:553; reports.py:545; test_watch.py:78;
  test_reports_asks.py:39.
- `reports.Box.write` [tools/reports.py]: reports.py:137, :463 (sweep), :523 (hook); test_close_check.py:116, :143;
  test_done_guard.py:36.
- `inbox.send` [tools/inbox.py, unchanged]: rebuildq.py:405, :449, :524, :696; gemini_agent.py:686; actions.py:189; new:
  reports.py, gemini_agent.py `pump_spinning`, inbox.py CLI.
- `actions.owner`, `owner_context` [board/actions.py]: actions.py:106, :115, :178-181; watch.py:554-556; handoff.py:363-367;
  test_actions.py:108-118; new: `task_roles`.
- `tell.py send` from a program [tools/tell.py]: load-invariants.mjs:200 only (worker_allowlist.py:70 refuses it to workers).
- A second copy of the owner rule stays: `gemini_agent.ask_roles`/`task_pool` (:452, :634-635, :686), which also honours
  `--pool world`. Named here for the code health review, not folded.

## Deletes
- board/watch.py: `agent_reports`, `told_file`, `load_told`, the reports `told` set and `nudge`, `spinning_lines`, its told
  file, two docstring paragraphs.
- tools/tasks.py: `spinning`.
- checks/load-invariants.mjs: the `tell.py` spawn.
- Tests: test_watch.py `SpinningTest`; test_worker_allowlist.py `Spinning` and its then unused `import watch` (:30,
  which ruff in the gates would flag); the `spinning_lines` half of test_builder.py
  `test_spinning_sees_builder_run_folder...` (its `run_folder` and stale asserts stay).
- After landing (orchestrator, gitignored): notes/watch-told-<8 hex>.json and the 19 notes/watch-told-spinning-*.json.

## What the board watch loses
The `agent report ...` and `spinning:` lines go, with their per-session told files. The report nudge goes too, so the
`land together:` and idle lines come at their own 5-minute look instead of right after a report. The watch still stops at
handover. Quiet, clash, missing, disk, busy, idle, land together and park stay in it under the Monitor until T-6038 moves
them to one standing process.

## What the player will see
Nothing. Anita sees one change: a failed load check on 8800 no longer appears in her board's message feed; it reaches
the trainworld orchestrator, which tells her if it matters. No player text, no changelog item.

## Edit time and derived state
- **Edit time:** no game code. builder.py's hook reads one small runs log and one told file per builder call; the
  Gemini runner the same every 2 s; TASKS.md is parsed only when a message goes.
- **Derived state:** `spinning-told.json` per run folder (the tags already sent), rebuilt from the runs log on each look
  and gone with the run folder. Reports need none: ids are content hashes and `write` is True once.

## Production files
board/actions.py, board/watch.py, tools/inbox.py, tools/reports.py, tools/gemini_agent.py, tools/claude_agent.py,
tools/builder.py, tools/tasks.py, checks/load-invariants.mjs, docs/orchestrator.md, docs/orchestrator-ref.md,
docs/orchestrator-world.md. Tests: board/test_actions.py, board/test_watch.py, tools/test_gemini_agent.py,
tools/test_claude_agent.py, tools/test_builder.py, tools/test_worker_allowlist.py, tools/test_inbox.py.
No overlap with running trees (t6028, t6027). T-6035 and T-6037 plans touch other sections of the same three docs.

## Tests (inbox.send patched to a list, T-6014's pattern; `testroot.make` roots)
- test_actions.py: `task_roles` gives (world, main) for a world-line task, for "T-main,T-world", and (main, world) otherwise.
- test_gemini_agent.py: `pump_spinning` sends once at 3, nothing at 4, once at 6 with "refuses", nothing after the
  refused row or a pass, and runs tagged with another run folder don't count (cases of the two deleted tests). A run
  ending with status timeout announces once with "timeout" and the report id, and no report text.
- test_claude_agent.py: the fake `run_until` in `test_second_hold_ends_claude_run_with_report_and_reason` (:291, its
  definition at :296) takes `tick=None`, or that test breaks. New test copied from it: a fake `run_until` that returns
  (None, True) drives `run` to the limit, and the run announces once with "timeout" and the report id.
- test_builder.py: three failing runs logged under the builder's run folder, then one builder call sends one message;
  an exception inside `pump_spinning` leaves that call's verdict as it was. Hook (`run_stop` there): a stop from a
  registered session that is not on an Orchestrator line announces; one from the live orchestrator's session doesn't.
- test_inbox.py: the `send` command line delivers to the role given first.
- **Stop rules:** if `check()` is not reached while agy runs a long command (T-6014 relies on it), stop and report. If
  any existing test_inbox, test_rebuildq, test_actions or test_builder expectation changes, stop: send, routing and
  verdicts don't change here. If a test would reach the real inbox folder, stop.
- **Done:** `venv/Scripts/python.exe -m unittest trainworld/board/test_actions.py trainworld/board/test_watch.py
  trainworld/tools/test_inbox.py trainworld/tools/test_gemini_agent.py trainworld/tools/test_claude_agent.py
  trainworld/tools/test_builder.py trainworld/tools/test_worker_allowlist.py trainworld/tools/test_rebuildq.py`, then
  `node trainworld/checks/gates.mjs --change tooling`. Budget: tooling, no game run, no benchmark.

## Side points
- **Builders' shells and the inbox variables:** no longer a gap on master. builder.py `bash_input` starts every builder
  Bash command with `unset CLAUDE_CODE_MESSAGING_SOCKET CLAUDE_CODE_MESSAGING_TOKEN` (builder.py:166-168, asserted at
  test_builder.py:103); builders have no PowerShell, `judge` refuses any other command-running tool, and `read_refusal`
  blocks the inbox folder. Nothing to fix; had it been open, that `unset` line was the one-line fix.
- **Her question, the 30-minute track worker log look:** keep it as it is: messages now cover spinning, timeouts and
  ends, but a worker busy on the wrong thing still shows only in its log.

## Estimate
- Similar tooling landings (landings.jsonl:410-428, gemini run folders): T-6034 +240/-96 in a 6-minute Neon run; T-6032
  +193/-97 in 7; T-6014 +225/-23; T-6002 +455/-141 in about 55 minutes with a continuation.
- This one: about +260/-150 over 19 files: **about 35-50 min** of one Neon run, plus a rebase. Builder: **Gemini Neon**
  (tooling); every command above is a worker's.

VERDICT: simplest
