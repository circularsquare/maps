VERDICT: simplest

1. Moving the full Rust run from pre-merge to a single serialized post-landing runner on `master` (with `snap8800` and release steps gated on the green `sim/` hash) is the simplest model for this three-day trial; no second model is kept beside it, and T-7324's `--and` round bench can stay untouched for easy rollback.
   - Cut from the plan to keep it small: drop any special "stay idle when `finish` holds the cores" logic — once `finish` swaps `test --full` for `check` (which claims 0 cores, [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L37)), normal `cores.py` claims plus checking `landing.lock` are enough.
   - rule: no 8800 build or game release ships from a commit whose full sim tests have not passed; exceptions: none (the `--fix` landing bypass is internal to `finish` while master is red, and players never see it).

2. edit time ok
   - Tooling and orchestrator docs only; no simulation or app edit path is touched.

3. derived state: one shared master-test state file (last green `sim/` tree hash, plus the red failure summary and landings since last green), updated by the post-landing runner and read by `finish`, `snap8800.py`, and release steps.
   - Recomputing it on demand (a 10–35 min full Rust suite) is the wait this task removes, and keying green on `git rev-parse <commit>:trainworld/sim` means any `sim/` edit automatically invalidates it without manual refresh points.

4. visible: as asked
   - No player-visible strings, UI, or gameplay changes.

5. limits: ok
   - No speed or memory stop rule, no game rule/penalty/test limit removed, and no track-rule rows added or edited.

6. gaps: seven concrete gaps to fix in the plan before launch:
   - **Missing production files & `landing-checks.mjs` trap:** [T-7780-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7780-plan.md#L25) omits [landing-checks.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/landing-checks.mjs#L109-L121), [freeze.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/freeze.py#L834-L860), and [deploy.py](file:///C:/Users/anita/projects/maps/trainworld/tools/deploy.py#L160-L215). In `landing-checks.mjs:109`, `compile: true` currently drops `typecheck`, `ruff`, `pipeline tests`, and `held saves` — `finish` must swap only `'rust tests'` to `'rust compile'` while keeping those rows AND keeping `rust tests` in the `worker` list for builders. Gating `freeze.py build` and `deploy.py preflight` (not just `publish.md`) enforces item 4 for releases.
   - **Shared stamp vs. per-worktree `tw-sim-tested`:** [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L550-L555) writes `tw-sim-tested` into the running tree's own git dir. A post-landing runner must use a detached worktree (so `master` moving mid-run doesn't mutate `sim/` under `cargo test`), which won't write the main tree's `.git/tw-sim-tested`. Store the green `sim/` hash and red report in one shared file under `trainworld/data/work/` (like `wasm-rebuild/built.json` at [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1249)).
   - **Detached worktree disk, `park`, and `worktrees`:** Put the runner's detached worktree under `.tw-trees/` so [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L390-L444) hard-links `_seed/target` (saving ~5–10 GB and cold builds) and [disk.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/disk.py#L391-L413) prunes its `incremental/` folder. Add its name to `ALWAYS_SKIP` in [worktrees.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/worktrees.py#L13) (otherwise `watch.py` alerts every 12 h) and guard its `target/` in [park.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/park.mjs#L50-L56) while its lock is live.
   - **Session survival:** Start the post-landing runner with `startHidden` ([hidden.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/hidden.mjs#L6-L13), WMI via [start_hidden.ps1](file:///C:/Users/anita/projects/maps/trainworld/tools/country/start_hidden.ps1#L28-L30)), not `warm-seed --bg`'s `Popen` ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L1462-L1473)), which silently drops `CREATE_BREAKAWAY_FROM_JOB` on `OSError` and dies with the session.
   - **Collision with `maybeWarmSeed()`:** [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L255-L263) (`L1733`) already spawns `agent_cargo.py warm-seed --bg` (3 cores, compiling both test binaries + WASM) right after every sim landing. Running both simultaneously claims 6 cores and compiles the same `sim/` twice; serialize them (e.g., let the post-landing runner trigger `warm-seed` on green) or disable `maybeWarmSeed` overlap.
   - **Red master notice, fix flow, and manual trigger:** `inbox.py send --role main` ([inbox.py](file:///C:/Users/anita/projects/maps/trainworld/tools/inbox.py#L209-L216)) handles delivery and offline backlog automatically. Specify the fix flag on `finish` (and disallow mixing non-fix sim trees in `--and`, plus clarify `agent-tree.mjs land`), and provide a manual trigger command for direct `git revert`s or the first run after T-7780 lands (printed by `snap8800.py` / `finish` refusals).
   - **Nightly & existing tests:** [standing.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/standing.mjs#L143) only checks `liveHolder()?.pid || !mainWasmFresh()` — have it skip/wait when master's sim is red or untested so it doesn't spend 90 min filing false tasks. Update existing tests that assume pre-merge `--full`: [chain.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/chain.test.mjs#L87) and [landing-checks.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/landing-checks.test.mjs#L12-L50). The `node --test` done command is allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L214-L216). (`close_check.py` and `held-saves.mjs` are unaffected once `landing-checks.mjs` keeps the non-Rust rows.)

## Goals

- T-7780 has no `{goal:...}` head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L889-L892).
- goals: none further away

CHECK: PASS WITH FIXES
