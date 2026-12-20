1. Does a simpler model exist?
VERDICT: simplest
- Moving `store()` to `twpaths.wasm_store()` gives one owner for [snap_wasm.py](file:///C:/Users/anita/projects/maps/trainworld/tools/snap_wasm.py#L91-L92) and [twpaths.py](file:///C:/Users/anita/projects/maps/trainworld/tools/twpaths.py#L216-L234), and `HOLD_WORDS` folds three copies in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L351) (`:351`, `:566`, `:598`) plus `codex_rules`.
- Routing restore through `agent-tree.mjs` (`workerRefusal`) avoids Codex's bare `--` matcher break and keeps `.git/worktrees/<t>/index.lock` out of Astra's sandbox; self-checking `bench_hold.ps1` via `worker_allowlist.py` reuses `verdict` instead of duplicating bench parsing or widening the sandbox; `safe_output()` in `twpaths.guard()` fixes cp1252 stdout once for every venv tool.

2. Does it bring edit time back?
edit time ok
- Tooling only (`tools/`, `checks/`, `docs/`); no `sim/` or `app/` code touched.

3. Does it add derived state?
derived state: none new (updates existing copy record `tw-copied-game-json.json` in [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L360-L383))
- `restoreFiles` drops restored paths from `copiedFile` in its only writer (`agent-tree.mjs`), keeping the file itself (emptied, not removed, per [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L382)).

4. Does the player see anything unasked?
visible: as asked
- No player-visible changes, strings, or changelog items.

4b. Limits, stop rules, and track rules?
limits: ok
- No fixed speed/memory stop numbers, no removed penalties/rules/test limits, 0 track rule rows added or rewritten.

5. Gaps?
gaps: four small fixes needed before launch
- **Breaking test not listed:** [test_worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_worker_allowlist.py#L868-L891) (`test_sandbox_roots_covers_writable_worker_folders`) asserts `writable_dirs - excluded <= roots`. Adding `wasm_store()` (a directory) to `twpaths.writable()` will fail that test unless `twpaths._prefix(twpaths.wasm_store())` is added to `excluded` there (matching `_seed/readers`, since it is written only by unsandboxed `bench_hold.ps1` -> `snap_wasm.py`, not inside Astra's sandbox). State this in the plan so the worker neither widens `sandbox_roots` nor stalls on a test-expectation ask.
- **`bench_hold.ps1` PowerShell 5.1 quoting & script path:**
  - In Windows PowerShell 5.1, passing a string variable containing `"` to a native command (`& python ... $line`) strips unescaped inner double quotes, so `worker_allowlist.py` will receive `-Run node ...` without quotes and refuse every call ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L352) requires `-Run "..."`). Reject `"` / CR / LF in `$Run`, escape `"` as `\"` when passing `$line` to `python`, and fail closed on any `$LASTEXITCODE -ne 0` (not only `-eq 1`).
  - Resolve `worker_allowlist.py` via `Join-Path $maps 'trainworld/tools/worker_allowlist.py'` (like `cores.py` at [bench_hold.ps1](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/bench_hold.ps1#L101)), not a cwd-relative path, so `test_bench_hold.py`'s temp-folder stub is actually called.
- **`restoreFiles` path/copy-record hygiene & `landings.test.mjs`:** normalize `\` to `/` before checking `startsWith('trainworld/')` and before deleting keys from `copiedFile`, and run `isLink` on the target path itself as well as each parent folder. Note [landings.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/landings.test.mjs#L212) matches `/a worker runs only rebase or continue/` and will need updating if `workerRefusal`'s message adds `restore`.
- **Done command:** add [test_snap_wasm.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_snap_wasm.py#L14-L45) (covers `build_lock`/`put`/`take` in edited `snap_wasm.py`) and `trainworld/tools/test_win_pin.py` (parses edited `bench_hold.ps1`) to the `unittest` command.
- **Readers:** verified via `git grep` — no other callers of `snap_wasm.store()`, `TREE_SUBCOMMANDS`, `workerRefusal`, `codex_rules`, or `copiedFile` missed.

6. Goals?
goals: none further away
- Neither T-6627 nor T-7225 carries a `{goal:...}` tag; all new refusals are worker-only and never reach players.

### Permission review (per [agents.md](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator/agents.md#L111-L116))
1. **Astra `bench_hold.ps1` (`codex_rules` allow prefix `HOLD_WORDS`, both slash forms):**
   - *Allows:* Codex runs `bench_hold.ps1` unsandboxed for any arguments after the prefix; inside a worker run (`TW_WORKER_RUN`), `bench_hold.ps1` validates its rebuilt command line through `worker_allowlist.py` (`verdict`), restricting workers to `-Cores 1..8`, `-Timeout <int>`, and `-Run` matching `bench_forms` (`edit_bench.mjs`, `perf_bench.mjs run|compare|build . --label <tree>[-name]`, `fps_bench.mjs <dist>/<tree>[-name]`, or own scratch `.py`/`.mjs`; no `--baseline`, `--published`, `--shots`, `..`, `-Restore`, `-Name`, or `-Interval`).
   - *Could write or delete:* `artifacts/trainworld/benchhold/*`, `cores.py` claims, process affinities (restored in `finally`), `notes/edit-ledger.jsonl` / `notes/perf-ledger.jsonl`, own `perfbench/dist/<tree>*`, and `wasm-store/`. Own scratch `.mjs` scripts run unsandboxed in Node (no `twpaths.guard()`), matching Gemini and Claude's existing boundary ([agents.md](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator/agents.md#L120-L121)).
   - *Required guard:* include every bound parameter (`-Restore`, `-Name`, `-Interval`, etc.) in the rebuilt line, reject `"` / CR / LF in `$Run`, and exit 2 on any `$LASTEXITCODE -ne 0`.
2. **`agent-tree.mjs restore <own tree> <path>...` (Astra `codex_rules`, Gemini `agy_tree_allow`, Claude via `node` + `workerRefusal`):**
   - *Allows:* `git checkout HEAD -- <rels>` inside the worker's own worktree for `trainworld/...` paths (no absolute paths, no `..`, no links).
   - *Could write or delete:* overwrites tracked files under `trainworld/` in the worker's own worktree back to `HEAD` and updates its worktree `index` and `tw-copied-game-json.json`. Cannot delete untracked files, traverse junctions, or touch the main tree or other worktrees.
3. **`twpaths.writable()` adding `wasm_store()` (`maps/.tw-snap-target/wasm-store`):**
   - *Allows:* worker Python processes to create, write, rename, or delete under `.tw-snap-target/wasm-store/` (including `data/work/world_run/locks/index.lock` and `<key>.lock`).
   - *Could write or delete:* cached full WASM builds and locks in `.tw-snap-target/wasm-store/` only — a content-addressed, hash-verified rebuildable cache (not `data/`, `notes/`, `.git/`, or main `app/src/wasm/`). Excluded from Astra's `sandbox_roots`.

CHECK: PASS WITH FIXES
