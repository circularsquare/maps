VERDICT: simplest
Dropping L3's frozen code copy (`simbin.frozen_code`, `rebuildq.code_command`, `TW_CODE_DIR`, `run_redirect`'s copy rewrite) and refusing pipeline/checks landings while a job is live removes ~170 lines of indirection and reuses existing owners (`state.json`, `batch-*` locks, `landing.lock`).

2. edit time ok
Tooling and pipeline only; touches no game/sim/app edit path. Adds one `rebuildq.py busy` subprocess per landing tree in [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1014-L1024).

3. derived state: none
Live jobs are read directly at check time from `state.json` (`load_state`, `pid_alive`) and `data/work/world_run/locks/batch-*.lock` (`freeze.live_runs`, [freeze.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/freeze.py#L380-L383)), which already own that state.

4. visible: as asked
No direct player-visible change, no player text, no changelog item; unblocks rebuild jobs (Bolivia's airport move first) as asked in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L74-L76).

4b. limits: ok
No fixed speed or memory stop rules; `pipeline/test_*.py` compares against master in the same run. Only deletes tests for the deleted frozen-code copy ([test_freeze_app.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_freeze_app.py#L65-L120), [test_rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_rebuildq.py#L515-L524)).

5. gaps: two small fixes needed before/during build (readers table is otherwise complete against master and `.tw-trees/t6655`, with expected line shifts in [rebuildq.py](file:///C:/Users/anita/projects/maps/.tw-trees/t6655/trainworld/tools/rebuildq.py#L825-L920) after T-6655):
- **Path prefix normalization in `busy(files)`:** `agent-tree.mjs`'s `tw` (`pre.tw`) and the smoke command ([T-6700-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6700-plan.md#L156)) pass `trainworld/pipeline/...`, whereas `run_commit.OUTPUTS` ([run_commit.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/run_commit.py#L38-L42)) and the unit tests ([T-6700-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6700-plan.md#L143-L144)) omit the `trainworld/` prefix. `busy(files)` must normalize `\` to `/` and strip an optional leading `trainworld/` before matching `("pipeline/", "checks/")` and `run_commit.OUTPUTS`.
- **Two `wait_landing` calls in `test_job_leases_one_sim_...`:** patching `shared_lock.wait_landing` ([test_rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_rebuildq.py#L706-L712)) will fire twice — once in `exec_job` after `begin` and once in `simbin._stage` ([simbin.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/simbin.py#L250)) — so the test's `events` assertion should expect both.
- Minor note: in `landTree` ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1007)), `stageLanding(dir)` commits dirty work as WIP before the loop, so on refusal master is untouched and the work stays on the branch (rather than the tree being strictly untouched).

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L74) carries no `{goal:...}` tag on T-6700, and nothing in the plan regresses any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md).

refuse: ok
Waiting for a 1–5 hour job would either hold `landing.lock` and stall all other landings or add a second wait/lock-order protocol; refusing immediately with `rebuildq.py pause` is simpler and safe. The two-sided ordering — landing takes `landing.lock` then reads `state.json`/`batch-*.lock`, while `exec_job` ([rebuildq.py](file:///C:/Users/anita/projects/maps/.tw-trees/t6655/trainworld/tools/rebuildq.py#L848-L888)) writes `running` and `Run.go` ([world_run.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L614)) takes `batch-*` before calling `shared_lock.wait_landing` — guarantees one side always sees the other without deadlocking, leaving only the small pre-start import window already noted in the plan.

CHECK: PASS WITH FIXES
