# T-5985 plan: builders on the board, spinning line, time limit

Planner: Opus helper, read-only, 2026-12-09. One landing, about 70 minutes.

## What actually goes wrong (found, not assumed)

The board already lists builders, by the same path it used for Agent-tool subagents before 12-08, and that path was never removed:
`builder.py new` -> `gemini_agent.prepare_run` -> `tasks.py start T-x --agent <name>` -> a row in `notes/board-live.json` -> board/build.py -> the Agents panel.
t5984's guard.log shows it: `13:08:46 tasks.py start: exit 0 ... board: t5984 on T-5984`.

It vanishes at its first report. reports.py's SubagentStop hook (`reports.py:519`, `box.release_from_board(rec.get("board"))`) runs
`tasks.release` on every report, which drops the row and clears the task's taking mark. A builder's first report is usually
the "Code written" stop (docs/orchestrator.md, sim work): t5984 handed back at 13:34:47 (guard.log line 107), the orchestrator
sent the Neon review at 13:37, and it went on working off the board (board-live.json at 18:38Z holds only t5853). A SendMessage
resume puts nothing back, while a runner's `resume` re-runs `prepare_run` and so `tasks.py start`. The subagent builders before
12-02 had the same drop; the Code-written stop (T-5739, 12-07) makes it happen on nearly every builder.

The spinning line is silent for builders for another reason: `tasks.spinning` filters the tree's agent-cargo runs log by
`run_history.run_folder(root, ag)`, which looks only in `{claude,gemini}/agents/` and returns "" for a builder, while the
builder's runs are recorded under its run folder name (builder.py `bash_input` sets TW_WORKER_RUN = the builder run folder).

## Simplest model

The board row in board-live.json stays the one owner of "who is working" (launch puts it there; landing, `done` or
`release` take it off). A builder's report is a pause, not an end, so it does not take the row off. No new lister of live
runs is needed: the board, `handoff.py status` ("agents on the board", the `--wake` board line), the watch's quiet line
and `tasks.py check` all read board-live.json already, so keeping the row fixes every one of them at once.
The ideal from the brief (one function listing live runs of all three kinds) would add a second notion of "live" beside the
board row, for a builder that has no pid; it is not needed. `claude_agent.py list` / `gemini_agent.py list` and the
"agent runs" section of handoff.py stay runner-only: they show pids and runner history, which a builder does not have.

VERDICT: simplest (the planner's own view; the plan check gives the real verdict)

## Changes (files)

A. Board (`trainworld/tools/reports.py`, ~4 lines). In the hook loop, release only when the stopping agent is not a builder:
   `meta_for(path).get("agentType") != "tw-builder"` (meta of t5984: `"agentType":"tw-builder"`). Take the name from
   `builder.AGENT_TYPE` (import builder is light: twpaths only at top). A builder then leaves the board when its tree lands
   (agent-tree.mjs finish runs `tasks.py release <tree>`, line 1202), on `tasks.py done`, or `tasks.py release <name>`.
B. Spinning (`trainworld/tools/run_history.py`, ~6 lines). `run_folder` also looks in `claude/builders/*/state.json`:
   `runner_runs(root, where=RUNNER_DIRS)` gains a `where` argument; `run_folder` passes runner dirs plus `("claude","builders")`.
   `sources()` and `stale_runner_agents()` keep runner dirs only (a builder state.json has no status or pid, so it would read
   as stale and be dropped from the board; and builder tries are already counted from agent-tokens.jsonl).
   Builder state "started" is `gemini_agent.now()` local time like a runner's, so `_latest_runner`'s 5-minute rule matches.
C. Time limit (`trainworld/tools/builder.py`, ~30 lines). `new --timeout` (default 90, as claude_agent.py) into state.json.
   In `judge`, after `bound_run`: the session started at the first guard.log line after the last `SubagentHandback allow`
   line, else at state "started" (so a SendMessage after a report starts a fresh clock; read the log's last ~8 KB).
   Past the limit, allow only Read/Grep/Glob, Edit/Write of `gemini_agent.notes_file(tree, task, name)`, and
   SubagentHandback (without `report_held`: the T-5577 write-up ends regardless); refuse everything else with
   `gemini_agent.wrapup_prompt("your time limit of N min is up", note)`, the runners' own write-up text. Reuses T-5577's text
   and notes path; adds no prompt copy.
D. Docs: builder.py docstring (the limit, one line); orchestrator-ref.md "Reports" line: "a builder stays on the board until
   its tree lands or is released". No other doc names the release-at-report rule for builders.

## Readers (searched; each with its owner)

- board-live.json agents (owner: tasks.py take/release): board/build.py:297 `filter_live_agents`; board/watch.py:226
  `quiet_lines`, :247 `spinning_lines`; tasks.py:1298 `cmd_check`, :636/:671 `cmd_launch`, :746 `release`;
  reports.py:197 `board_agents`; handoff.py `section_agents`, `board_line`. All unchanged; all see the builder once A lands.
- release callers: reports.py:519 (A changes it), gemini_agent.py:704 (runner exit), :858 (stop), agent-tree.mjs:1202 (landing).
- run_history.runner_runs: :300 `sources`, :253 `stale_runner_agents`, :245 `run_folder` (only this one gains builders).
- run_folder: tasks.py:1248 `spinning`; test_claude_agent.py:292.
- builder runs folder `claude/builders` (owner: builder.runs_dir): builder.py, tasks.py:1152 `RUN_LOGS`, test_builder.py,
  test_quiet.py:84; B adds run_history. Copy note for the report: three spellings of that path (builder.runs_dir,
  tasks.RUN_LOGS, run_history); folding them into builder.runs_dir is optional, if it stays a net delete.
- guard.log format (owner: builder.write_log): tasks._runs_mtime reads its mtime only; C adds the one reader of its lines.

## Done command and tests

- `venv/Scripts/python.exe -m pytest trainworld/tools/test_builder.py trainworld/tools/test_claude_agent.py trainworld/tools/test_worker_allowlist.py trainworld/tools/test_quiet.py trainworld/tools/test_reports_asks.py trainworld/board/test_build_live.py trainworld/board/test_watch.py -q`
  then `node trainworld/checks/gates.mjs --change tooling`. worker_allowlist.py: both "gemini: allowed, claude: allowed".
- New tests, in test_builder.py (its fixtures make a builder run): (1) a SubagentStop for a tw-builder meta leaves its board
  row and taking mark; a plain subagent's report still releases. (2) `run_folder` returns the builder's run folder, and
  `watch.spinning_lines` prints one line for 3 failing runs tagged with it (copy test_worker_allowlist.py:652).
  (3) past the limit Bash is refused with the write-up text, the notes file edit and SubagentHandback are allowed even while
  `report_held` would hold; a call after an allowed handback line starts a new clock.
- What breaks: nothing expected; test_build_live and test_watch rows have no builder meta. Fixture: none needed beyond these.
- Edit time: none (tooling only). Derived state: none (the clock is read from the append-only guard.log).

## Estimate and freeze

About 70 minutes for one Neon or Sonnet builder (A 15, B 15, C 30, gates 10); one landing. Adds about +40 code lines and
+60 test lines and deletes none, so it does not meet the tooling freeze's net-delete rule on its own; it is her direct 12-09
ask (P1). If the freeze is held strictly, A and B (about +10 lines) land now and C waits for 12-14 as its own task.
Builder note: builder.py is the live guard of every builder; the change goes live at landing, not in the tree.

## What the player will see

Here the "player" is Anita on the board. A builder stays in the Agents strip, and its task stays in In progress, from its
launch until its tree lands or the orchestrator releases it, including while its "Code written" stop is reviewed and after
it is told to carry on. Today it disappears at its first report and its task looks free. A builder that reruns one failing
test filter three times shows on the watch's spinning: line like a worker. A builder past its time (90 minutes by default)
is told to write its notes and report, and its report arrives in the inbox as usual. Nothing in the game changes.

## Other things to restore (from the 12-08 switch to helpers-via-audit-tools, T-5822)

- Agent tool refused to trainworld orchestrators (orchestrator.py agent_guard), removed helpers-as-subagents in 849805f8e
  (12-08): restored by 16d4e49a4 (12-09, plus copy_guard and the tw-builder exemption). Restore: done already.
- Quiet check from subagent transcripts (tasks.transcripts_mtime, orchestrator_sessions, first_prompt_head, SESSION_LINE;
  about 95 code and 100 test lines), removed in c1784c1c3: builders got guard.log instead (0376c0626). Restore: no. A
  read-only helper launched on the board (`--design`/`--review`) now has only its start time, so one over 45 minutes gets a
  false quiet: line; rare, and the old code was the biggest piece T-5822 deleted. File it if it shows up.
- orchestrator.md "quiet-agent checks on Agent-tool subagents" (c1784c1c3): covered by guard.log for builders. Restore: no.
- orchestrator-ref "Helpers are read-only ... claude_audit.py or the Explore/Plan type" (c1784c1c3): rewritten by
  eb586a76b as "Helpers are Agent-tool subagents". Restore: done already.
- The six "Before go" questions and the "Design check before the first code run" (c1784c1c3): folded into the one plan
  check, not tied to subagents. Restore: no.
- Board listing itself: never removed (tasks.py launch/start -> board-live.json since T-4661, 11-28). Restore: nothing;
  part A fixes the early release.
