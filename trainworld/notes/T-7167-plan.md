# T-7167 plan: the watch judges quiet on the worker's own log

Written against master 44ce0832b. Agent tooling only: no track rules, no player text, no goal touched. Nothing here
was built. It does what the task asks; the one side effect (the Claude fallback runner, below) is named under
"Not asked for".

## Why the watch missed t7121
- `tasks.quiet_minutes` counts an agent alive while its board start, any file in `RUN_LOGS` for its run folders, or
  (once those are over 45 min) a changed file in its tree is younger than `STALE_MIN` (45).
- For Gemini, `RUN_LOGS` lists `agy.log`, `agy-cli.log` and `runner.txt`. **`agy-cli.log` is agy's own language-server
  log**, not the session's: while the agy process lives it writes background polls (`loadCodeAssist`,
  `fetchAvailableModels`, token refresh) at most 6 minutes apart, whatever the agent is doing.
  - Measured (scratch/plan-T-7167/cli_gaps.py, 60 Gemini runs of 12-18 and 12-19): the longest gap between
    `agy-cli.log` lines in any run is 360 s, also in runs with a 57-min (t7078) or 30-min (t7110) `run_command`.
  - So a live agy never reads as quiet for more than about 6 minutes: a worker hung inside one tool call can't get
    a quiet line at all.
- t7121: `agy.log` (now `agy-1.log`) ends at 11:48:31 with step 132 ACTIVE (`node .../verify_crash.mjs`, which never
  returned; notes/T-7121-diagnosis.md). agy stayed alive in that call until the 13:15 stop, so `agy-cli.log` kept
  ticking. Its 11:29-13:15 copy is gone (the file is rewritten each session; today's starts 14:08), so this is read
  from the 60 other runs, not from t7121's own file.
- t7112's line at 48 min fits the same cause: it reported at 12:00:38 and stayed on the board until its 17:57
  landing with agy gone, so nothing wrote `agy-cli.log` and the 5-minute look fired at 45-50 min.
- The tree and game server did not cause this one (t7121's scratch, Chrome profile and play log are outside its
  tree; live trees today list only edited sources), but the tree is a second sign of life the goal says must not
  count, and it can hide a hang the same way (a stuck check writing into an untracked folder).

## Simplest model and invariant
- **Invariant: an agent's quiet time is the minutes since the newer of its board start and the newest line its
  session or its runner wrote to its own run log (`agy.log`, `codex.jsonl`, `guard.log`, `runner.txt`). Nothing a
  process it started, or agy's own service, writes counts.**
- That is a delete: `agy-cli.log` leaves `RUN_LOGS`, and the tree look (`tree_mtime`) goes. No new signal.
- `runner.txt` stays: the runner writes it only at real events (tree, Vite, game start, "agy started", messages
  delivered, restarts, report; `gemini_agent.py` `say`, same in `codex_agent.py`), never on a timer. It covers the
  2-3 minutes after a resume when the old `agy.log` was set aside and the game is still starting, so a resumed run
  isn't flagged before its session writes.
- Nothing simpler works: lowering `STALE_MIN` or reading `agy-cli.log` line kinds would still let agy's polls (or a
  later agy version's other lines) keep a hung worker alive; only dropping the file keeps the rule "the session's own
  steps".
- Accepted consequence (the goal's own wording): a single tool call longer than 45 min (t7078 had one of 57) now
  gets a quiet line. The line asks "stuck or finished?", which is the right question then too.
- Track rules: 0 rows added, 0 removed.

## Changes
- **trainworld/tools/tasks.py**
  - `RUN_LOGS`: Gemini's logs become `agy.log`, `runner.txt`. Its comment names them as the session's and runner's
    own logs.
  - `STALE_MIN`'s comment: "run log unchanged" only, no tree.
  - `quiet_minutes`: minutes since the newer of `started` and `run_log_mtime`; None when neither reads. The
    two-step "ask the tree only when old" logic and its docstring lines go.
  - `tree_mtime`: deleted (its one caller was `quiet_minutes`).
  - `cmd_check`: the quiet problem reads "wrote nothing to its run log for N min; if it has finished, tasks.py
    release <name>" (drop "changed no file in its tree").
- **trainworld/board/watch.py**
  - `quiet_lines`: the line reads "quiet: <name> (<task>) wrote nothing to its run log for N min; stuck or finished?
    (tasks.py release <name> if finished)".
  - Module docstring, the quiet look: "board agent whose run log stayed unchanged for 45 minutes".
- **trainworld/tools/test_quiet.py**, `QuietMinutesTests`, one new test, the t7121 shape: a Gemini run folder with
  `state.json`, `agy.log` and `runner.txt` set 50 min old (`os.utime`), `agy-cli.log` written now, board start 60
  min ago. It must show `quiet_minutes` above `STALE_MIN`. The existing four tests stay as they are and must pass.

## Readers, from a search (owner: tasks.py for all but the watch line)
- `RUN_LOGS`: tasks.py:1417 (definition), tasks.py:1424 `run_log_mtime` (only reader).
- `run_log_mtime`: tasks.py:1503 `quiet_minutes` (only reader).
- `tree_mtime`: tasks.py:1505 `quiet_minutes` (only reader; goes).
- `quiet_minutes`: board/watch.py:191 `quiet_lines`; tasks.py:1633 `cmd_check`; test_quiet.py:75, :76, :83, :88.
- `STALE_MIN`: tasks.py:97, :1504, :1634; board/watch.py:192; test_quiet.py:76, :83.
- Quiet line text (owner watch.py `quiet_lines`; tasks.py `cmd_check` has its own wording): board/watch.py:194,
  tasks.py:1635. Nothing parses it: test_quiet.py checks agent names only, test_watch.py:285-300 mocks the lines.
- `agy-cli.log` writers stay as they are (gemini_agent.py:818, :862, :895, `cli_log=`): it is still agy's debug log
  beside the run, just not a sign of life.
- The `.claude/hooks/orchestrator.py` Stop hook and `.agents/hooks/orchestrator_agy.py` no longer call
  `quiet_minutes` (orchestrator.py:5); no change there.

## Deletes
- `agy-cli.log` from `tasks.RUN_LOGS`.
- `tasks.tree_mtime` and its git call (about 0.5 s per agent whenever start and log were over 45 min).
- The tree half of `quiet_minutes` and of both quiet lines' wording.

## What the player will see
Nothing. The orchestrator gets a `[watch, automatic] quiet:` line for a Gemini worker hung in a tool call within
45-50 minutes of its last step, where today it gets none until agy exits.

## Not asked for
- The Claude fallback runner (`claude_agent.py`, last run 12-14; builders replaced it 12-09) has no live log
  (`claude -p --output-format json` writes `claude.json` at the end) and its run folder is not in `RUN_LOGS`. Today
  only its tree edits keep it alive; after this it reads as quiet 45 min after its start. Switch it to
  `--output-format stream-json` so `claude.json` is a live log and add it to `RUN_LOGS`, or leave it since it's
  unused? I'd leave it and say so if it is ever started again.
- Idea: the quiet line could name the step still open in `agy.log` (for t7121, "`node .../verify_crash.mjs` since
  11:48"), so the orchestrator knows what to look at without opening the log. Worth a small follow-up?
- Idea (from T-7121's diagnosis): agy's `run_command` has no timeout of its own, so one hung script holds a worker
  until its 120-minute limit. A per-call limit in the runner would end the hang itself; the quiet line only reports it.

## Edit time and derived state
- No game code. The watch's 5-minute look gets cheaper: no git call per agent.
- Derived state: none. Quiet is read from file times on each look, as now; `watch-state.json`'s told set is unchanged.

## Production files
- trainworld/tools/tasks.py#STALE_MIN#RUN_LOGS#tree_mtime#quiet_minutes#cmd_check
- trainworld/board/watch.py#quiet_lines (and its module docstring)
- trainworld/tools/test_quiet.py#QuietMinutesTests
- Read only: trainworld/tools/gemini_agent.py, codex_agent.py, builder.py, agy_session.py.
- Overlap: no open tree has changed these files (t7151, t7156b, t7156c, t7162, t7177, t7179 checked 12-19 17:30).

## Done command, fixture, budget
- `venv\Scripts\python.exe -m unittest trainworld/tools/test_quiet.py trainworld/board/test_watch.py`
- `node trainworld/checks/gates.mjs --change tooling`
- Fixture: `_make_root` and the run-folder setup of `test_gemini_agent_log_keeps_live_and_avoids_prefix_collision`
  in test_quiet.py.
- Stop rule: if an existing test in either file fails for anything but the line wording, stop and report it.
- Budget: tooling; no game run, no benchmarks.
- After landing, the orchestrator drops the handoff's stopgap ("read workers' agy.log ages every 40 min").

## Estimate
- Similar Astra runs on 12-19 (run folder start to end): t7113 18 min (+23/-27), t7104 27 min (+4/-10), t7102 42 min
  (+53/-26). This is about +20/-30 lines in three files with one test: **about 25 min, Astra (codex_agent.py)**.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing; the orchestrator gets quiet lines for hung Gemini workers
gaps: the Claude fallback runner loses its only sign of life (question above); a tool call over 45 min now reads as quiet, as the goal says
