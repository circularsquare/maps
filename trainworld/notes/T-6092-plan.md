# T-6092 plan: agent runs and core claims recognise their own process, not a reused pid

Written 12-10 against master e9083d767; revised after Neon's check (notes/T-6092-check.md, item 5). Paths are under `trainworld/` unless they start with `cores.py` (maps root). Nothing here was run.
One landing, tooling (freeze exception: `gemini_agent.py stop` could taskkill an unrelated Chrome tree, a real data-loss risk).

## Simplest model and invariant
- **Invariant: a stored pid is never trusted alone.** A record names a process by `pid` plus `born` (that process's start time, epoch seconds to 0.01 s, written beside the pid). It is that process only if one helper, `cores.alive(pid, born, since)`, says so.
  - `born` given: the process exists and its start time equals `born`.
  - Old record (no `born`), `since` given (the record's own write time): the process exists and started no later than `since` + 2 s. This is the rule `cores.ancestors` already uses (cores.py:153: "a parent that started after its child is a stranger"). A reused pid always belongs to a process born after the record was written.
  - Neither: pid only, as today. Kept only for the lock files listed under "Cousins".
  - Start time unreadable (OpenProcess refused) while `born` or `since` is given: not ours, so False.
- **Start time** comes from `cores.lineage` (cores.py:118-145), which already reads it on Windows (GetProcessTimes) and Linux (/proc stat; cores.py runs on the AWS bench machines). A new `cores.born(pid)` turns it into epoch seconds: FILETIME / 1e7 - 11644473600 on Windows; `btime` from /proc/stat + ticks / SC_CLK_TCK on Linux.
- **Why nothing simpler works.**
  - Pid alone is the bug.
  - The command-line check play.mjs uses (play.mjs:89-94) costs a PowerShell call per check, and `list` checks every run.
  - The "born before the record" rule alone needs no new field. But it leaves a window of about 1-2 s: record times are whole seconds, and a runner that crashes right after writing its state can have its pid reused inside that window. It also has no time to check against for the Vite pid, which starts after the record. So new records store `born` (exact), and the record-time rule is only the fallback for records written before this landing.
  - The fallback is needed: 8 dead "running" records from 11-30 to 12-02 sit in artifacts/trainworld/gemini/agents, and runs live at landing time have no `born`. Treating old records as "gone" would let `resume` start a second runner on a live run. Treating them as "alive by pid" keeps the 8-day bug.

## Changes
- **cores.py**
  - New `born(pid)`, built on `lineage`.
  - `alive(pid, born=None, since=None)` with the rule above (existing callers that pass a pid only are unchanged).
  - `cmd_claim` (:357) adds `born` for `record_pid`. `set_waiting` (:249) adds `born` for its own pid.
  - `prune` (:219-221) and `load_waiting` (:238) pass `born` and `since=t`.
  - Module docstring :46: "a claim whose process (pid and start time) is gone".
- **tools/run_history.py** owns the runner record's process fields.
  - New `born(pid)` and `same_process(pid, born, since=None)`: False without a pid or without born/since, else `cores.alive`. The import lives in the existing `_pid_alive` (:223-234).
  - New `run_alive(r, pid_alive=None)`: checks status "running" and a pid itself, then `same_process(r pid, r born, latest_start(r))`. The status and pid checks stay in `run_alive`, outside `same_process`, so tests that mock `same_process` still see a record with no pid as dead. `pid_alive` is the board tests' seam (a function of the pid alone).
  - `stale_runner_agents` (:251-263) uses `run_alive`. `_pid_alive` stays pid-only for the lock callers.
- **tools/gemini_agent.py**
  - `run` (:822) and `continued` (:532, shared with claude_agent resume) write `born` with the pid.
  - `open_game` (:357) records `vite_born`, and `prepare_run` (:440) copies it.
  - `close_game` (:393) ends the Vite tree only if `run_history.same_process(vite_pid, vite_born)`. Otherwise it says "vite pid N not stopped: not running, or not the process this run started" (a Vite that already exited lands here too). An old game without `vite_born` is never killed.
  - `run_rows` (:1023), `resume_run` (:1105), `stop_runs` (:1134) and `say_cmd` (:1160) use `run_history.run_alive(r)`.
  - Docstring :15 and :23-24 say "its runner process" for "pid alive".
- **tools/claude_agent.py** `run` (:432): writes `born` with the pid.
- **tools/handoff.py** `landing_line` (:151): `run_history._pid_alive` replaces the deleted `gemini_agent.alive`.
- **Tests** (no process is started, stopped or killed; every fixture uses this test's own pid):
  - test_cores.py: a claim with this process's pid and a wrong `born` is dropped by `list`; with the right `born` it is kept; an old claim (no `born`) whose `t` is before this process started is dropped.
  - test_gemini_agent.py:
    - `stop_runs` on a "running" record with this process's pid and a wrong `born` calls no taskkill (`sh` mocked) and still marks the run stopped;
    - `run_rows` shows that record as dead?;
    - `close_game` with a wrong `vite_born` calls no taskkill.
  - Every patch of `gemini_agent.alive` that judges a run moves to `run_history.same_process`, never to `run_alive`:
    - test_gemini_agent.py:278, :306, :503 and :508.
    - test_orch_status.py:51 (side_effect becomes a lambda of pid plus the other arguments).
    - board/test_build_live.py:98 and :109.
  - **Trap:** mocking `run_alive` with `return_value=is_alive` breaks test_gemini_agent.py:290-294. There a "running" record has no pid, is passed `is_alive=True`, and must still read dead?.
  - test_orch_status.py:116 (landing lock, pid only) moves to `run_history._pid_alive`.
  - test_run_history.py:505 poses this test process as a runner started minutes ago, so under the new rule it is a stranger. This failure is expected.
    - `Fixture.runner` (:45) gets a `born=None` parameter, written into state when given.
    - Line 505 passes `born=run_history.born(os.getpid())`.
  - board/test_build_live.py:119 and test_running_now.py pass `alive_fn` and are unchanged.

## Readers and writers of stored pids (from grep), with their owner
- **Runner state.json `pid` (+ new `born`); owner: run_history.**
  - Writes: gemini_agent.py:822 run, :532 continued; claude_agent.py:432 run.
  - Reads: gemini_agent.py:1023 run_rows (also through handoff.py:117 agent_runs), :1105 resume_run, :1134-1135 stop_runs (taskkill /T), :1145 print, :1160 say_cmd; run_history.py:261 stale_runner_agents (board/build.py:241 filter_live_agents, and tasks.py:615; neither needs a code change); handoff.py:127 worker_lines (display only, unchanged).
- **state.json `agy_pid`; owner: none.** Written at gemini_agent.py:886 and :908, read nowhere: deleted (see Deletes).
- **state.json `game.vite_pid` (+ new `vite_born`); owner: gemini_agent open_game/close_game.**
  - Writes: :357, :440.
  - Read by close_game :393 (taskkill /T), which is called from :378, :962, :1136 and claude_agent.py:545.
- **cores.json claim `pid` (+ new `born`); owner: cores.py.**
  - Write: :357 (pid from `claim_pid` :265-272).
  - Reads: :219-221 prune; :278 enclosing (runs after prune, unchanged); :291 and :311 display; board/build.py:212 parses `list` text (display).
- **cores-waiting.json `pid` (+ new `born`); owner: cores.py.** Write :249. Reads :231, :238, :244, :317.
- **Old records without `born`:** judged by their own write time (`resumed`, else `started`, through `latest_start`; a claim's or waiting row's `t`). Old games without `vite_born`: never killed.
- **Kills by pid that stay as they are:**
  - claude_agent.py:338, checks/pack_gate.py:1068, pipeline/world_run.py:596 and :1562 kill through a live Popen handle (a pid can't be reused while its handle is open).
  - tools/ops/restart_serve.py:64 kills pids matched by command line just before.
  - play.mjs:217-219 is guarded by `ours()` (command line).
  - play.mjs:249 and cores.mjs:212 select processes by profile path or from a live list.
- **Cousins, pid-only, no kill, left alone:**
  - Bounded by an age limit: agent_cargo.py:96-103, :173, :235 locks; pipeline/shared_lock.py:213-237; agent-tree.mjs:130, :164, :1008 locks; edit_bench.mjs:77.
  - Display only: board/build.py:295 and handoff.py:161 landing lock; mcp_server.mjs:214.
  - Unbounded, so a reused pid stalls them (no data loss):
    - rebuildq.py:291-292 (:322, :432, :645): a job stuck "running" holds the queue;
    - agent-tree.mjs:1135 WASM-rebuild markers;
    - win_pin.py:468 and cores.mjs:152-155 core-pin registry: a stale pin hides cores.
  - rebuildq could take `since=started` with no writer change (about 3 lines). I'm unsure it is worth a task: file it as an ack, not a task.

## Deletes
- `gemini_agent.alive` (:1051-1055). The five copies of "status running and pid set and pid alive" (gemini_agent.py :1023, :1105, :1134, :1160; run_history.py :261) become one `run_alive`.
- State field `agy_pid` (:886, :908): it becomes a local. The runner.txt line (:888, :910) keeps the pid for anyone reading the log.
- Net change is still an addition (about +80/-25 lines); the freeze allows it as a data-loss fix.

## What the player will see
Nothing. Anita and agents will see the following:
- `gemini_agent.py list` and `claude_agent.py list` show a run whose runner is gone as dead?, even when Windows has given its pid to another program. The 8 old "running" records from 11-30 to 12-02 show as dead? at once.
- `stop` never ends a process the run didn't start.
- The board drops such runs from "running now".
- `cores.py list` drops a claim whose process is gone, even when its pid was reused.
- No player text and no changelog item.

## Edit time and derived state
- Not game code.
- Derived state: none. `born` is written once beside the pid, by the process that writes the pid, and is never repaired.

## Production files (for --files)
- cores.py: born, alive, prune, load_waiting, set_waiting, cmd_claim, module docstring
- trainworld/tools/run_history.py: born, same_process, run_alive, stale_runner_agents
- trainworld/tools/gemini_agent.py: run, continued, open_game, prepare_run, close_game, run_rows, resume_run, stop_runs, say_cmd, alive (deleted), module docstring
- trainworld/tools/claude_agent.py: run
- trainworld/tools/handoff.py: landing_line
- Tests: trainworld/tools/test_cores.py, test_gemini_agent.py, test_orch_status.py, test_run_history.py, trainworld/board/test_build_live.py

## Done command and checks (never stop or kill any process to test)
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_cores.py trainworld/tools/test_gemini_agent.py trainworld/tools/test_orch_status.py trainworld/tools/test_run_history.py trainworld/tools/test_claude_agent.py trainworld/board/test_build_live.py trainworld/board/test_running_now.py`
- `node trainworld/checks/gates.mjs --change tooling`
- Read-only checks against the real files, after the tests pass:
  - `venv/Scripts/python.exe trainworld/tools/gemini_agent.py list --all`: the 8 old "running" records read dead?, and every run that is really live reads running.
  - `python cores.py list`: every claim of a live process is still there. The list prunes the shared ledger, so run it only after test_cores passes.
- Never run `stop`, `taskkill` or `cores.py release` to test. The stop path is covered by the mocked `sh` test.

## Estimate
- Similar finished Neon tooling runs:
  - T-6083: +75/-21, 4 min.
  - T-6087: +97/-11, 7 min plus a 2.5-min fix round.
  - T-6061: +255/-38, 7 min.
  - T-6097: +165/-55, about 20 min over three sessions.
- This one: about +80/-25 over 5 files plus 5 test files, so **10-15 min of Neon**, or **20-25 min** with one fix round. Builder Gemini Neon. One landing, no split.

VERDICT: simplest
edit time: not game code
derived state: none
visible: nothing for players; list, board and cores.py stop trusting a reused pid, and stop never kills another program's process
gaps: the fallback for old records keeps a window of about 2 s (old records only); rebuildq, WASM markers and the core-pin registry keep pid-only checks (stall risk, no kill), to file as an ack if wanted
