# T-6142 plan: a finish keeps the close check's "not done", and never acts on a tree whose worker runs

**Call from the plan check (orchestrator 8, 12-11; notes/T-6142-check.md, PASS WITH FIXES):** fix the four gaps its
item 5 lists before building on the parts they touch; they win over the text below.

Written against master aec30a1ff. Paths are under `trainworld/` unless they start with `artifacts/`. Nothing here was run.

## What actually happened on 12-11 (from the finish log and the orchestrator's transcript)
- The finish command carried `--rest T-6140` (the save check's timing race, an unrelated task).
- `close_check.check` turns any "not done" into a pass when `rest` is given (close_check.py:229-230). So Opus's "not done: is_stub_leg_without_open is a new special case" printed as `T-6119: Close check (Claude Opus): not done: ...` and finish went on. The orchestrator read that line as a refusal.
- **The retry is not what let it past.** Attempt 1 would have landed the same commit had master stood still.
- At 13:21:40Z the orchestrator resumed the Neon worker in t6119 with a rebuild note (state.json "continued", gemini_agent.py:536). It also committed the plan's new call to master (b004286f0).
- That commit failed the fast-forward. finish rebased the tree under the running worker, landed eaf3b1200 at 13:23:17Z (landings.jsonl:535) and rebuilt the WASM (about 7 min).
- Then `removeTree` ran with no liveness check. `keepSeed` got EPERM and `worktree remove --force` deleted the git link, losing the worker's rework.

## Simplest model and invariants
- **I1, one owner for the verdict: a "not done" from the close check always refuses.**
  - `close_check.check` is the only place that decides. `--rest` no longer turns "not done" into a pass. It becomes evidence: the brief lists each rest task's head line and Goal, and says that what they hold is not missing here.
  - The reviewer then answers "done" when the gap really is in T-y, and "not done" when it isn't (12-11: the stub-leg case is not the save check's race).
  - The check runs once in `parseFinish`, before anything changes. A refusal exits there, so no attempt exists, first or retry, that could land past it.
- **I2, one owner for "a worker runs in tree X": the run folders.**
  - Runners (gemini_agent.py, claude_agent.py) write `state.json` {tree, status "running", pid, born, resumed} at start and at every resume (gemini_agent.py:827-828, :536; claude_agent.py resumes through `gemini_agent.continued`, :449). They write status done, timeout or stopped when they report (:987).
  - `run_history.run_alive` already checks the status and `same_process(pid, born, since)`.
  - Builders (builder.py `new`) write `claude/builders/<run>/state.json` with `kind: builder` and no pid. Their life is `guard.log`: one verdict line per tool call, and a session ends at `SubagentHandback allow` (builder.py `_session_lines`, :216).
  - finish, land, remove and park all ask that one function. finish and land ask it before they touch the tree, before every fast-forward, and before removal. A worker that is alive now, or showed life since this finish began, refuses.
- **Why not the board** (`live_trees.py` -> `filter_live_agents`): a board row with no runner state counts as live forever (run_history.py:280). Every builder tree would then refuse removal at finish, because finish releases the board row only after removal (agent-tree.mjs:1533). And once released, a later `remove` would see nothing live. The run folders hold the process facts the board derives from. Reading them directly removes the board row from the question.
- **Why nothing simpler works:**
  - Re-running the close check on a retry costs minutes and still passes under `--rest`.
  - A "don't resume a worker during finish" rule is the written rule this task replaces: it failed on 12-11.
  - A content fingerprint of the tree has to exclude the changelog and game-json writes finish makes itself. Liveness asks the real question.

## Changes
- **tools/close_check.py**
  - `check`: delete the `if rest:` pass. Pass `rest` to `write_brief`.
  - The refusal text, when rest was given, says the named tasks don't hold the missing item.
  - `write_brief` gets `rest`. For each id it adds the head and Goal from `task_lines` under "Open tasks holding the rest (what they hold is not missing)". An id not in TASKS.md shows as such, as `task_lines` already does.
  - Docstring (:13) and the `--rest` help (:243) are updated.
- **tools/builder.py:** new public `session_open(run)`, true when guard.log has no `SubagentHandback allow` yet or has lines after the last one, using `_session_lines`. New `last_life(run)` gives the epoch of guard.log's last line (else state `started`), using `_parse_local`.
- **tools/run_history.py**
  - New `ALL_RUN_DIRS = (*RUNNER_DIRS, ("claude", "builders"))`. `run_folder` (:275) uses it instead of its inline tuple.
  - `run_alive`: a `kind == "builder"` run is alive iff `builder.session_open(run dir)`, imported lazily. Runners are unchanged.
  - New `busy_trees(root, since=None)` returns {tree lower-cased basename (or name): "<run folder> (<kind>, pid N | session open | resumed <time>)"}. A run counts when `run_alive`, or when `since` is given and its life is at or after it: `latest_start` for runners, `builder.last_life` for builders.
- **tools/ops/live_trees.py**
  - Prints `busy_trees(maps root, --since epoch)` as a JSON object.
  - The board-live.json read, `--live` and the `board/build.py` import go.
  - The docstring says it answers "which trees have a worker", from the run folders.
- **checks/agent-tree.mjs**
  - `STARTED = Date.now()` at module load (a finish or land is one process).
  - `liveTreeNames(since)` passes `--since` when given, drops `--live`, and returns a Map (name -> what holds it) or null.
  - New exported `busyRefusal(name, live)`: the two live lines moved out of `removeRefusal`, reworded "a worker runs in it (<what>): wait for its report or stop it" and "the run folders could not be read (live_trees.py failed)...". `removeRefusal` keeps only the lost-files check.
  - `removeTree(dir, branch, { force })`: unless force, `busyRefusal(basename, liveTreeNames(STARTED))` fails before `keepSeed`. The `remove` command passes `force` and keeps `removeRefusal` (lost files) under `!force`; its own live check goes. finish never passes force.
  - `parseFinish`: `busyRefusal(name, liveTreeNames())` right after `treeOf`, before the close checks (a usage-style `bad`, nothing changed). The close check then reads a still diff.
  - `landTree`: `busyRefusal(..., liveTreeNames(STARTED))` once before `restoreGameJson`, and again right before each `merge --ff-only`. The second runs before every retry's rebase too, since a retry only follows a failed ff.
    - A refusal before the ff fails with "the commit waits on the branch, nothing of master was changed", the same state the "master kept moving" path leaves. It does no reset in a tree a worker is using.
  - `parkVerdict`: its label becomes "a worker runs in it". `parkTrees` uses the Map's `has`.
  - Header comment (:4-14, :22): `--rest` is "tells the close check which open tasks hold the rest", and finish/land/remove refuse while a worker runs in the tree.
- **docs/orchestrator-ref.md**
  - :104-105: "not done" always refuses; `--rest T-y` makes the reviewer weigh T-y's Goal.
  - Add one line: finish and land refuse while the tree's worker runs or has run since the finish began. Wait for its report, then finish again.

## Readers, from a search
- `close_check.check` / `--rest`: close_check.py:246 (main); agent-tree.mjs:1326-1331 `closeCheckArgs` (unchanged; it still passes --rest); test_close_check.py:72, :88-94. Owner: close_check.check.
- `write_brief`: close_check.py:215 only.
- `tasks.py done --rest` (T-5839's report guard, tasks.py:999-1010, :1411): a separate guard, unchanged. `--close-check` sentence: tasks.py:1053-1054, unchanged.
- `run_alive`: run_history.py:287 (board stale check, runner runs only, unaffected); gemini_agent.py:1027, :1102, :1131, :1157 (gemini runs only, unaffected). Owner: run_history.run_alive.
- `runner_runs` default dirs: build.py:502, watch.py:247, run_history.py:283, :329, unchanged. `ALL_RUN_DIRS` is read by run_folder (:275) and busy_trees.
- `live_trees.py`: agent-tree.mjs:1597-1602 only (test_live_trees.py). Owner: run_history.busy_trees.
- `liveTreeNames`: agent-tree.mjs:1614 (park), :1796 (remove), plus the new calls in parseFinish, landTree, removeTree.
- `removeRefusal`: agent-tree.mjs:1796; remove.test.mjs:8, :34, :47-48.
- `removeTree`: agent-tree.mjs:1510 (finish), :1799 (remove).
- `landTree`: agent-tree.mjs:1464 (finish), :1711 (land).
- `parkVerdict`: agent-tree.mjs:1625; park.test.mjs:14-21.

## Deletes
- close_check.py `check`: the `if rest: return 0, ...` pass (the bypass that let eaf3b1200 land).
- live_trees.py: the board-live.json read, the `--live` option and the `board/build.py` import.
- agent-tree.mjs: `removeRefusal`'s two live lines (moved to `busyRefusal`, one owner); the `remove` command's separate live check (now inside `removeTree`); `liveTreeNames`' `--live` argument.
- run_history.py `run_folder`: its inline dirs tuple (now `ALL_RUN_DIRS`).
- test_live_trees.py: the two board-row tests (replaced by run-folder ones).
- test_close_check.py: the assert that `rest` passes a "not done" (:94).

## What the player will see
Nothing. Players see no change. Anita sees fewer wrong landings: a task the close check calls not done stays open, and a tree stays on disk while its worker is still working in it. finish says which run holds the tree. No player text and no changelog item.

## Edit time and derived state
- **Edit time:** not game code. Each `liveTreeNames` call reads about 1,600 state.json files, the guard.log of builder runs, and pid checks only for "running" ones: about 1 s. That is at most 4 calls per finish, against its 10-20 minutes of checks and WASM.
- **Derived state:** none. Liveness is read from the files the runners and the builder hook already write, at each check. Nothing new is stored.

## Production files
- trainworld/tools/close_check.py#check#write_brief#main
- trainworld/tools/test_close_check.py#test_not_done_refuses_unless_rest
- trainworld/tools/builder.py#session_open#last_life
- trainworld/tools/run_history.py#ALL_RUN_DIRS#run_alive#run_folder#busy_trees
- trainworld/tools/test_run_history.py#*  (new test class only)
- trainworld/tools/ops/live_trees.py#*
- trainworld/board/test_live_trees.py#*
- trainworld/checks/agent-tree.mjs#liveTreeNames#busyRefusal#removeRefusal#removeTree#parseFinish#landTree#parkVerdict#main
- trainworld/checks/remove.test.mjs#*  (the live test only)
- trainworld/checks/park.test.mjs#*  (the two label asserts)
- trainworld/docs/orchestrator-ref.md (finish section, :102-107)
- Read only: gemini_agent.py, claude_agent.py, board/build.py.
- **Overlap:** none of the files is in an open tree (t6119b landed; T-6140's tree changes checks/t1826-saves.mjs only).

## Tests (each says what it must show)
- **test_close_check.py**, `test_not_done_refuses_unless_rest` becomes `test_not_done_refuses_even_with_rest`:
  - with an open T-8 in TASKS_MD, `rest="T-8"` and a "not done" answer give exit 1;
  - the brief holds T-8's head line and Goal;
  - with a "done" answer and `rest="T-8"`, the result is `(0, "Close check (Neon): done.")`.
- **test_run_history.py**, new tests on a temp root:
  - a gemini run in tree t1 with status running and `run_alive` patched true is busy;
  - the same with status done is not busy;
  - the same, done but with `resumed` after `since`, is busy;
  - a builder run whose guard.log ends `SubagentHandback allow` is not busy;
  - one with a later line, or with no handback yet, is busy.
  - Fixture: test_builder.py:260-269's builder state.json.
- **test_live_trees.py:** the CLI prints a JSON object keyed by lower-cased tree; a missing artifacts folder prints `{}`.
- **remove.test.mjs:** :45-49 becomes `busyRefusal`: a Map naming the tree refuses with "a worker runs in it"; `null` refuses. `removeRefusal` with a clean tree and no live argument is null.
- **park.test.mjs:** the label in :15-16.
- **No game run, no Rust, no standing check.** The fixture for the 12-11 shape is a unit test, not a replay.

## Done command
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_close_check.py trainworld/tools/test_run_history.py trainworld/tools/test_builder.py trainworld/board/test_live_trees.py trainworld/board/test_build_live.py`
- `node --test trainworld/checks/remove.test.mjs trainworld/checks/park.test.mjs`
- `node trainworld/checks/gates.mjs --change tooling`
- At landing, the orchestrator runs `venv/Scripts/python.exe trainworld/tools/ops/live_trees.py` from the tree once, because a worker may not run agent-tree.mjs beyond rebase. It must name exactly the trees whose runs `gemini_agent.py list` shows as running, plus any builder still out. That reads the real run folders.
- Stop rule: test_builder.py:269 (`builder is not stale`) and test_build_live.py keep passing unchanged. They prove the board's own liveness did not move.

## Estimate and builder
- **Similar tooling landings:** T-5841 (remove refusal, +133/-19), T-5851 (close check, +206/-53) and T-5893 (+103/-13). Each landed 10-20 min after launch (launches.jsonl and landings.jsonl rows on 12-08 and 12-09), built by Claude.
- **This one:** about +110/-45 lines over 9 files, Neon. **About 50-60 min**, with a rebase.
- **Builder:** Gemini Neon (tooling). Every command above fits its rules: `python -m unittest`, `node --test` on checks/*.test.mjs, gates (worker_allowlist.py:62, :164).

VERDICT: simplest
edit time ok (tooling; about 1 s per liveness read, at most 4 per finish)
derived state: none
visible: nothing for players; finish refuses not-done landings and keeps a tree whose worker runs
gaps: a builder resumed by SendMessage shows life only at its first tool call (seconds); a builder whose session died without a handback keeps its tree until `remove --force`. Both fail safe (tree kept). The orchestrator should hear that 12-11's real cause was `--rest` passing an unrelated "not done", not the retry.
