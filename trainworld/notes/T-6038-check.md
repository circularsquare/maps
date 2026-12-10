VERDICT: simplest
`serve.py` already stands detached on 8800, runs one timed script in a daemon thread (`history_loop` at [serve.py](file:///C:/Users/anita/projects/maps/serve.py#L716-L727)), and sends inbox messages (`actions.Announcer`). Folding `watch.py tick` into a shared `script_loop` with one `watch-state.json` avoids a second daemon, avoids importing `watch.py` into `serve.py`, and deletes the Monitor loop and ~250 per-session told files.

2. edit time ok
Tooling only; no game code touched.

3. derived state: none (operational state only)
`trainworld/notes/watch-state.json` (written only by `watch.py tick` via `shared_lock.write_atomic`, timestamp read by `handoff.py status`) stores cadence next-due times, told sets, `busy`/`disk` memory, and `last_idle` — not a derived copy of other data. `notes/watch-shared.json` is unchanged.

4. visible: as asked (after fixing `agent-tree.mjs:53` below)
Players see nothing. Anita sees no new window once the `windowsHide` fix below is included; disk chime/toast behaves as before and now also runs between sessions.

4b. limits: ok
No fixed speed/memory stop rule; no penalty, rule, or test limit removed.

5. gaps:
- **`serve.py` is outside a worker's sparse worktree ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1667), [ARCHIVE.md](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L10)):** `agent-tree.mjs new` checks out only `trainworld/` and `.claude/`, and `finish` refuses files outside `trainworld/`. The plan puts `serve.py` in the worker's Production files and puts a `serve.script_loop` test in `test_actions.py`, where `HERE.parents[1]` ([test_actions.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_actions.py#L276)) has no `serve.py` in a worktree (fails `ModuleNotFoundError`). Split `serve.py` (and its `script_loop` test, or make `test_actions.py` import `serve` via `twpaths.maps()`) as an orchestrator edit on master, like T-6034 and `.claude/skills/takeover/SKILL.md`.
- **`serve.py` default-port check ([serve.py](file:///C:/Users/anita/projects/maps/serve.py#L46), [serve.py](file:///C:/Users/anita/projects/maps/serve.py#L795-L797)):** `serve(port)` overwrites global `PORT = port` at line 796 before starting threads. Compare `port == DEFAULT_PORT` (8800) before overwriting, or a second server on another port would still start the watch loop.
- **`watch.py` is still allowed for workers ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L59), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L70-L75)):** the plan's Readers table misreads [test_worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_worker_allowlist.py#L271) as "(a refused-command example, stays)" — line 271 is in the **allowed** loop (`assertIsNone(wl.claude_refusal(...))`), and line 342 (`"python trainworld/board/watch.py"`) is in the `both` **allowed** list. Add `watch.py` to `REFUSED_SCRIPTS` and update those two test lines (keeping `test_watch.py` allowed at `:332`).
- **Hourly console-window flash ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L53-L56)):** `git()` at module top level calls `execFileSync('git', ...)` without `windowsHide: true` (unlike [overlap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/overlap.mjs#L26)). When `serve.py` (`DETACHED_PROCESS | CREATE_NO_WINDOW`) runs `watch.py tick` -> `node agent-tree.mjs park` with `CREATE_NO_WINDOW`, Node has no console and spawning `git.exe` without `windowsHide: true` flashes a console window once an hour. Add `windowsHide: true` to `agent-tree.mjs:53`.
- **`last_idle` suppression on dropped send:** `idle` uses `backlog=False`. If `tick()` writes `last_idle = l` even when `inbox.send` returns `None` (between sessions), a newly taken-over trainworld orchestrator won't see the idle nudge for up to 1 hour. Store `last_idle` only when `inbox.send(...) is not None`.
- **Unlisted reader:** [.agents/hooks/orchestrator_agy.py](file:///C:/Users/anita/projects/maps/.agents/hooks/orchestrator_agy.py#L71) has a prefix allow for `watch.py` (stays for `pending`/`handled`, same as `.claude/settings.json`).

---

### Specific checks

1. **Can `watch.py tick` run twice at once or pile up when slow?**
   - **Within one `serve.py`: no.** `script_loop` (modeled on [serve.py](file:///C:/Users/anita/projects/maps/serve.py#L716-L727)) calls `subprocess.run(..., timeout=1800)` synchronously in one daemon thread and only sleeps 60 s after the child exits, so slow ticks delay the next tick instead of piling up. On Windows, `allow_reuse_address = False` ([serve.py](file:///C:/Users/anita/projects/maps/serve.py#L737)) blocks a second `serve.py` on 8800, and the port check keeps other-port servers off the watch loop.
   - **Edge case on `restart_serve.py`:** [restart_serve.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/restart_serve.py#L36-L37) kills only `serve.py` (`taskkill /PID <pid> /F`, no `/T`) and starts a new `serve.py` whose first tick runs immediately; if an old tick was mid-flight (e.g. during hourly `park`), it can overlap the new first tick briefly (at most a duplicate line or overwritten state).

2. **Does anything open a window on her screen?**
   - **Yes, once an hour unless fixed:** [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L53-L56) runs `execFileSync('git', ...)` at module load without `windowsHide: true` when `watch.py:285` runs `node agent-tree.mjs park` under detached `serve.py`. All other subprocesses in the chain (`serve.py` `script_loop`, [watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L187), `:244`, `:286`, [overlap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/overlap.mjs#L26), [cores.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/cores.mjs#L86), [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1599), [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L290), [disk.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/disk.py#L64)) pass `CREATE_NO_WINDOW` / `windowsHide: true`. (`disk.notify` intentionally shows a Windows toast notification on low disk, as before.)

3. **Can a worker reach the inbox send path through the new calls?**
   - **Cannot reach live inboxes, but the allowlist hole should still be closed:**
     - `worker_allowlist.py` currently **allows** workers to run `python trainworld/board/watch.py` (see gap above).
     - Even if a worker runs `watch.py tick`, two runtime guards stop it from reaching a live orchestrator: `twpaths.main()` raises `Refused` under `TW_WORKER_RUN` ([twpaths.py](file:///C:/Users/anita/projects/maps/trainworld/tools/twpaths.py#L107-L108)), and the venv audit hook `twpaths.guard()` blocks `open(pipe, "r+b")` in [inbox.py](file:///C:/Users/anita/projects/maps/trainworld/tools/inbox.py#L65) because `O_RDWR` is in `_WRITE_FLAGS` ([twpaths.py](file:///C:/Users/anita/projects/maps/trainworld/tools/twpaths.py#L229), `:236-256`). Under `TW_TEST_ROOT`, `inbox.inbox_dir()` redirects into the test root ([inbox.py](file:///C:/Users/anita/projects/maps/trainworld/tools/inbox.py#L31-L32)).
     - Adding `watch.py` to `REFUSED_SCRIPTS` closes the allowlist gap cleanly.

4. **Does every line the Monitor watch sends today still reach an owner?**
   - All 8 active look lines in [watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L414-L458) are mapped:
     - `disk`, `missing`, `quiet`, `clash`, `land together`: routed via `("main", "world")` or `actions.task_roles` (`("world", "main")` / `("main", "world")`) with `backlog=True` — always reach an owner or the backlog.
     - **Dropped (go nowhere) when no listed inbox is live (`backlog=False`):**
       - `idle` (`("main",)` only — dropped when trainworld is between sessions; fix `last_idle` above so it retries on takeover).
       - `park` (`("main",)` only — dropped when trainworld is between sessions; does not repeat once parked).
       - `busy` (`("main", "world")` — dropped only when *both* orchestrators are down; repeats hourly if still busy).
     - **Removed on purpose:** the per-session handover stop line ([watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L448)), no longer needed.

5. **Is the 20-minute estimate believable against the file list?**
   - **Yes for the worker run, once `serve.py` is moved out of the worker's brief.** The plan undercounts its own file list ("4 code files" vs. 7 code files including the 3 comment/docstring-only edits, 5 tests, 4 docs/gitignore = 16 worker files, plus `worker_allowlist.py`/`test_worker_allowlist.py`/`agent-tree.mjs` for the fixes), but the real code changes are concentrated in `watch.py`, `inbox.py`, and `handoff.py` (~+230/-120, comparable to T-6034's 5.5 min and T-6036's 7 min, well below T-6002's 22 min). If `serve.py` stays in the worker's brief, the sparse-checkout/`import serve` wall will blow past 20 min; moving `serve.py` to the orchestrator keeps the worker near 15–20 min and makes the orchestrator's hand-landing + `SKILL.md` + `restart_serve.py` ~10 min rather than 5 min.

CHECK: PASS WITH FIXES
