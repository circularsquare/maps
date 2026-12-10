# T-6038 plan: one standing watch messages each owner

Written 12-10 against master d0b256561, with T-6034 (632a4f314) and T-6036 (bec9d5c2a) landed. Paths are from the maps
root. Nothing here was run. Her 12-10 ask lifts the tooling freeze for this task.

## Simplest model and invariant
- **Invariant: every timed look runs on a clock that no session owns, and each line it finds goes once to the inbox of
  the role that owns it.**
- **The clock is serve.py**, which already stands (8800, her board) and already sends direct messages (the
  `actions.Announcer`, T-6034). It already runs one trainworld script on a timer in a daemon thread (`history_loop`
  starts `board/history.py record` every 5 minutes). The watch becomes a second row of that loop: `board/watch.py tick`,
  a fresh process every 60 s.
- **A tick is stateless code over one state file**, `trainworld/notes/watch-state.json`: when each look is next due,
  what each look already said (today's told sets), the busy and disk memory, the last idle line, and when the tick ran.
  New code is picked up at the next tick with no restart, and a crash costs one minute.
- **Owner per line**, with the rule T-6036 already uses (`actions.task_roles`):
  - about tasks (quiet: the agent's task; clash: the tasks of the named trees, from the board's agents; land together:
    its `--task` ids): that task's role first, the other as fallback;
  - about the machine (disk, missing, busy): trainworld first, world-data as fallback;
  - trainworld's own (idle, park): trainworld only.
  - Idle, busy and park are dropped when nobody can receive them (a backlog of stale idle lines is noise); the rest go
    to the backlog like every other message and arrive at the next `handoff.py status`.
- **Why nothing simpler works:**
  - Keep the Monitor: the problem itself. Each takeover arms it, it dies with its session, and nothing looks between
    sessions (a deleted shared folder is seen at the next landing).
  - Run the looks inside `handoff.py status`: they would run only when an orchestrator wakes, the very wait to remove.
  - Import watch.py into serve.py as a thread: stale code until someone restarts 8800, and a trainworld hang or
    exception would sit inside her map server.
  - A Windows scheduled task: a second standing host beside serve.py, and a new persistent system setting (her yes).

## Changes
- **trainworld/board/watch.py**
  - New `tick()`: loads the state file, runs each look whose time has come (cadences unchanged: busy 1 min; disk,
    quiet, clash, land, idle floor 5 min; shared 15 min; park and the idle repeat 1 h), sends each new line as
    `[watch, automatic] <line>` through `inbox.send` with the roles above, then saves the state (temp file and replace,
    `shared_lock.write_atomic`). The state records when the tick started.
  - `quiet_lines`, `clash_lines`, `land_lines` return (line, task ids) pairs so `tick` can route them. `clash_lines`
    maps tree names to tasks through the board's agents (`tree`, `task`); none found means trainworld.
  - `busy_line` keeps its caller-kept dict, now the state file's. `disk.Watch` gets its `last` level from the state file
    and gives it back.
  - A line sent with backlog off (idle, busy, park) counts as said only when `inbox.send` returns a role: the last idle
    line, and busy's told time, are stored only then. A trainworld orchestrator that takes over between sessions gets
    the idle line at its first tick, not an hour later.
  - `main`: the `watch` command becomes `tick`. `pending`, `handled`, `idle` and `shared` stay as they are.
  - The docstring says what runs it (serve.py, every minute), where lines go, and where the state lives.
- **serve.py (the orchestrator's edit on master, after the tree lands).** A worker's tree checks out only trainworld/
  and .claude/ (agent-tree.mjs `new`), and `finish` refuses files outside trainworld/. The tree's `watch.py tick` is
  complete without it; until this edit lands nothing runs the tick, and the old Monitor still works.
  - `history_loop` becomes one `script_loop(script, args, every, timeout)` that runs a script with `sys.executable`,
    `CREATE_NO_WINDOW` and a timeout, sleeps, and repeats; it never raises. `serve()` starts two:
    history.py record (300 s, timeout 120 s, as today) and watch.py tick (60 s, timeout 1800 s, since the hourly park
    alone may take 900 s).
  - The watch loop starts only when the `port` argument is 8800, compared before `serve()` overwrites the global
    `PORT`, so a second server on another port never sends twice.
- **trainworld/tools/worker_allowlist.py**: `watch.py` joins `REFUSED_SCRIPTS`, so a worker can't run a live tick;
  `test_watch.py` stays allowed. tools/test_worker_allowlist.py moves `{py} -u trainworld/board/watch.py` (:271) and
  `python trainworld/board/watch.py` (:342) from the allowed lists to the refused ones.
- **trainworld/checks/agent-tree.mjs** `git()` (top of the file): `windowsHide: true`, as overlap.mjs has. Without it,
  the hourly `agent-tree.mjs park` started from a detached serve.py flashes a console window on her screen.
- **trainworld/tools/inbox.py** `send`: a `backlog` keyword, default True. False returns None without writing
  inbox-unsent.jsonl when no inbox answers.
- **trainworld/tools/handoff.py**
  - New `section_watch`: "watch: last look N min ago" from the state file. With no file, or a tick older than
    20 minutes: "watch: no look for N min; serve.py runs it, restart 8800 with tools/ops/restart_serve.py". Full mode
    always; `--wake` only when it is stale.
  - `main` registers this session for the reports hook (`reports.Box.register`) when `inbox.session_roles` names it
    as trainworld's orchestrator. That was the only other thing `watch.py --session` did. Without it, the reports of a
    session two handovers back are dropped without anyone seeing.
- **Docs**
  - docs/orchestrator.md "Board inbox": the Monitor sentence goes. In its place: the watch's lines (idle, quiet, clash,
    land together, missing, disk, busy, park) arrive as `[watch, automatic]` messages from serve.py, and
    `handoff.py status` shows its last look.
  - docs/orchestrator-world.md:30: "(never run the watch loop)" goes. World data gets its own tasks' quiet, clash and
    land lines as messages.
  - .claude/skills/takeover/SKILL.md:52: "start the board watch now" goes. This is a `.claude` file, so the orchestrator
    or the settings changer edits it, as for T-6035.
  - docs/ops-checks.md:31, tools/ops/disk.py docstring (:8), tools/reports.py docstring (:20): who runs the disk line
    and who registers sessions.
  - tools/agent_cargo.py comments :944 and :954 still name "watch.py's spinning: line", which T-6036 removed. Fix the
    wording to name the `[spinning, automatic]` message (same stale-comment fault, found on the way).
- **trainworld/.gitignore**: `notes/watch-told-*.json` becomes `notes/watch-state.json`.

## Readers, from a search (each with its one owner after)
| Thing | Readers | Owner after |
|---|---|---|
| `watch.py --session` loop | docs/orchestrator.md:131; .claude/skills/takeover/SKILL.md:52; docs/orchestrator-world.md:30; tools/reports.py:20; .claude/settings.json:36, :46, :56, :66 and .agents/hooks/orchestrator_agy.py:71 (orchestrators' prefix allows, stay for pending/handled) | serve.py `script_loop` |
| workers may run `watch.py` | tools/worker_allowlist.py:70-75 (`REFUSED_SCRIPTS` lacks it); tools/test_worker_allowlist.py:271, :342 (allowed lists); :332 (`test_watch.py`, stays allowed) | worker_allowlist.py |
| `git()` without `windowsHide` | checks/agent-tree.mjs:53, run hourly by watch.py `park_check` (:285) | agent-tree.mjs |
| told files `notes/watch-told-*.json` | board/watch.py:63-71, :410-412; trainworld/.gitignore:23 | watch.py `tick` (watch-state.json) |
| `quiet_lines` / `clash_lines` / `land_lines` results | board/watch.py:410-434; tools/test_quiet.py:105-108; board/test_watch.py:80-94 | watch.py |
| `busy_line`, `disk_check`, `park_check`, `disk.Watch` | board/watch.py:416, :421, :426, :482 only | watch.py `tick` |
| `shared_check` / `notes/watch-shared.json` | board/watch.py:442, :488; checks/agent-tree.mjs:1218 (`watch.py shared` after a landing); board/test_watch.py:29-59 | watch.py (unchanged) |
| `idle_line` | board/watch.py:487; tools/test_upnext_short.py:59-67; board/test_watch.py:121-144; board/test_running_now.py:205 | watch.py (unchanged) |
| `Box.register` | board/watch.py:480; tools/reports.py:566; tools/test_builder.py:219, :289 | handoff.py `main` (new caller) |
| `history_loop` | serve.py:716, :797 | serve.py `script_loop` |
| `inbox.send` (new keyword, default unchanged) | board/actions.py:202; tools/reports.py:159; tools/rebuildq.py:405, :449, :524, :696; tools/gemini_agent.py:686, :754; pipeline/run_commit.py:360; pipeline/world_run.py:449; tools/test_inbox.py:106-283 | tools/inbox.py |
| `watch.py pending` / `handled` | board/actions.py:30; tools/handoff.py:364; docs/orchestrator.md:129, :131; docs/orchestrator-world.md:28-29; board/test_actions.py:256-271 | watch.py (unchanged) |

## Deletes
- watch.py: the `watch()` loop, its handover check (a session watch stopped when another session took over), the
  per-session told files, and the `watch` command with `--session`, `--poll`, `--disk-warn-gb`, `--disk-urgent-gb`
  (disk.py keeps its own thresholds for testing).
- serve.py: `history_loop` (folded into `script_loop`).
- Docs: the Monitor rule (docs/orchestrator.md:131), "start the board watch now" (takeover skill), "never run the watch
  loop" (docs/orchestrator-world.md:30).
- After landing (orchestrator, gitignored): the 250 or so notes/watch-told-*.json files.
- symbols: watch, quiet_file, load_told_file, history_loop

## What Anita and the orchestrators will see
No orchestrator arms or re-arms a Monitor at takeover any more. The idle, quiet, clash, land together, missing, disk,
busy and park lines arrive as `[watch, automatic]` messages, within a minute or so of what they report. They keep
coming through handovers, and between sessions a disk or missing line waits in the backlog for the next one.
The world-data orchestrator now gets quiet, clash and land lines for its own tasks; today they go to trainworld, or
nowhere. `handoff.py status` gets one line, "watch: last look 1 min ago", or a restart hint when serve.py is down.
Anita sees nothing new: no window, and the disk chime and notification as before, now also when no session is watching.

## Edit time
Not applicable: no game code.

## Derived state
One file, `notes/watch-state.json`, written only by `tick`. It holds what was already said and when each look is
next due, not a copy of anything it could look up. Losing it costs at most one repeated line per look and an immediate
first pass. `handoff.py` only reads its tick time. `notes/watch-shared.json` is unchanged and still shared with
`watch.py shared`.

## Production files
- Worker, code: trainworld/board/watch.py, trainworld/tools/inbox.py, trainworld/tools/handoff.py,
  trainworld/tools/worker_allowlist.py, trainworld/checks/agent-tree.mjs (one option); wording only:
  trainworld/tools/agent_cargo.py (two comments), trainworld/tools/ops/disk.py and trainworld/tools/reports.py (docstrings)
- Worker, tests: trainworld/board/test_watch.py, trainworld/tools/test_quiet.py, trainworld/tools/test_inbox.py,
  trainworld/tools/test_orch_status.py, trainworld/tools/test_worker_allowlist.py
- Worker, docs: trainworld/docs/orchestrator.md, trainworld/docs/orchestrator-world.md, trainworld/docs/ops-checks.md, trainworld/.gitignore
- Orchestrator on master, after the tree lands: serve.py and its test in trainworld/board/test_actions.py (outside the
  worker's tree); .claude/skills/takeover/SKILL.md (or the settings changer)
- **Overlap:** tree t6035 (T-6035, done, waiting to land) edits docs/orchestrator.md "At takeover start" (the next
  bullet), docs/orchestrator-world.md:30 (the same line) and the takeover skill. Launch T-6038 after T-6035 lands.
  T-6039 comes after this one.

## Tests (what each must show)
- test_watch.py `tick`, under `TW_TEST_ROOT` with `inbox.send` mocked: a quiet agent on a world task goes to
  ("world", "main"), one on a trainworld task to ("main", "world"); idle goes to ("main",) with backlog off; a second
  tick sends nothing new; a look not yet due is not called; the state file holds the tick's time.
- test_watch.py and test_quiet.py: the land, clash and quiet results carry their task ids (existing asserts unpacked).
- test_inbox.py: `send(..., backlog=False)` with no live inbox returns None and writes no inbox-unsent.jsonl.
- test_orch_status.py: the watch line, fresh and stale/missing.
- test_worker_allowlist.py: `watch.py` in both spellings is refused to both models; `test_watch.py` still runs.
- test_watch.py: a dropped idle send (send returns None) leaves the last idle line unset, so the next tick sends it.
- Orchestrator's, test_actions.py (it already imports serve from the maps root): `script_loop` runs `watch.py tick`
  with `CREATE_NO_WINDOW` and a timeout (subprocess.run mocked, sleep raising to end the loop), and `serve(8801)` starts
  no watch loop.

## Done command (a worker may run all; checked with worker_allowlist.py)
- `venv\Scripts\python.exe trainworld/board/test_watch.py`, `trainworld/tools/test_quiet.py`,
  `trainworld/tools/test_inbox.py`, `trainworld/tools/test_orch_status.py`, `trainworld/tools/test_worker_allowlist.py`,
  `trainworld/tools/test_upnext_short.py`, `trainworld/board/test_running_now.py` (each "gemini: allowed")
- `node trainworld/checks/gates.mjs --change tooling`
- After this landing a worker can't run `watch.py` at all. Even before it, twpaths refuses the main tree to a worker
  run and the write guard blocks the inbox pipe. `handoff.py status` is refused to workers; the orchestrator runs it.
- Orchestrator, after its serve.py edit: `venv\Scripts\python.exe trainworld/board/test_actions.py`.
- Budget: tooling, no game runs, no benchmarks.

## Starting, keeping alive, stopping
- **Started** by serve.py itself. After landing, the orchestrator runs `venv\Scripts\python.exe
  trainworld/tools/ops/restart_serve.py` once. It is already allowed; it stops only the PIDs whose command line is
  exactly `python serve.py`, and starts the new one with DETACHED_PROCESS and CREATE_NO_WINDOW, so no window opens.
  Then it checks for a fresh watch line in `handoff.py status` within 2 minutes, and stops its own Monitor watch with
  TaskStop: the old loop would otherwise double the lines until its timeout. A tick still running from the old
  serve.py (taskkill without /T leaves it) can overlap the new first tick once: at most one repeated line.
- **Kept alive**: serve.py is detached, so orchestrator handovers and Claude app restarts don't touch it. Each tick is a
  new process, so landings that change watch.py need no restart. After a PC reboot, serve.py comes back the way it does
  today: status shows 8800 down, and an orchestrator runs restart_serve.py.
- **Stopped** with 8800: stopping serve.py stops the clock. A tick that is running ends by its own timeouts. No broad
  kills, no separate switch.

## Estimate
- **Similar finished work** (Neon runs, artifacts/trainworld/gemini/agents/*/state.json; landings.jsonl): T-6034
  (+240/-96) 5.5 min run, 12 min launch to landing; T-6036 (+151/-102) 7 min, 10 min; T-6002 (+455/-141) about
  22 min active, 58 min.
- **This task**: about +240/-120. The worker touches 17 files, but the real code is in watch.py, inbox.py and
  handoff.py. **About 20 min worker run and about 40 min launch to landing**, plus about 10 min of orchestrator work
  (serve.py and its test, the takeover skill, the restart). The task head's 105 min (the Fable review's guess) is too
  high.
- **Builder: Gemini Neon.**

## Neon's check, folded in
notes/T-6038-check.md: "VERDICT: simplest", "CHECK: PASS WITH FIXES". All six fixes are right, checked against the code:
1. serve.py is outside the worker's tree: it and its test are now the orchestrator's edit on master.
2. The port check compares the `port` argument before `serve()` overwrites `PORT`.
3. Workers could run `watch.py`: test_worker_allowlist.py :271 and :342 are allowed lists, not refused ones (my
   misreading). `watch.py` joins `REFUSED_SCRIPTS`.
4. agent-tree.mjs `git()` gets `windowsHide: true`, or the hourly park would flash a window.
5. A dropped idle or busy line is not stored as said.
6. .agents/hooks/orchestrator_agy.py:71 is added to the readers table.
Also folded: the restart overlap note, the corrected file count, and about 10 min of orchestrator time in the estimate.
The coordinator decided that world data getting its own tasks' lines is fine.

VERDICT: simplest
