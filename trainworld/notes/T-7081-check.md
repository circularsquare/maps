1.
VERDICT: simplest
Reusing the landing's light `agent` WASM ([Cargo.toml](file:///C:/Users/anita/projects/maps/trainworld/sim/Cargo.toml#L153-L170)) would serve a different, slower module than shipped `wasm` ([snap_wasm.py](file:///C:/Users/anita/projects/maps/trainworld/tools/snap_wasm.py#L40-L43)), and reusing `.tw-snap`'s own last build misses whenever `sim/` changed. A single content-addressed store filled by a background `prebuild` runner on `sim/` landings is the simplest model that preserves the shipped module and cuts 8800 rebuilds to ~3 min.

2. edit time ok
Tooling only; no game or sim edit path is touched.

3. derived state: none
The store (`.tw-snap-target/wasm-store/<key>/`, ignored via [.git/info/exclude](file:///C:/Users/anita/projects/maps/.git/info/exclude#L9)) is a content-addressed cache keyed by `INPUTS`, toolchain versions, and wasm-pack flags, with an include-macro scan test guarding the three non-test external includes ([api.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api.rs#L63), [intercity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L111), [settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L203)).

4. visible: as asked
No game code, strings, or changelog item; Anita gets 8800 sooner with the same shipped files.

4b. limits: ok
Stop rule compares the post-landing 8800 rebuild time against master's 14.5 min from the same day's logs; no penalty, rule, or test limit is removed (only the overridden `CARGO_BUILD_JOBS=2` in [snapbuild.cmd](file:///C:/Users/anita/projects/maps/trainworld/checks/snapbuild.cmd#L7) and the manual sync note in [T-6708.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6708.md#L21)); 0 track rule rows added or rewritten.

5. gaps: five small implementation/table details to fix before or during build
- **Shared store root from worktrees:** [snap_wasm.py](file:///C:/Users/anita/projects/maps/trainworld/tools/snap_wasm.py#L34) computes `TREE` from `__file__`, which points to `.tw-trees/<name>` when invoked from a worktree ([edit_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs#L1168), [perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L216), [freeze.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/freeze.py#L849)). Resolve the store via `twpaths.maps()` ([twpaths.py](file:///C:/Users/anita/projects/maps/trainworld/tools/twpaths.py#L4)) so worktrees share the main `.tw-snap-target/wasm-store` and tests respect `TW_TEST_ROOT`.
- **Readers table miss for `CLAIM_WANT`:** [riders_check.py](file:///C:/Users/anita/projects/maps/trainworld/tools/release/riders_check.py#L80) calls `snap8800.claim_cores(name="riders")` using `CLAIM_WANT` as default `want` ([snap8800.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/snap8800.py#L41)), not just `build_env` at `:87`. Benign (`CLAIM_MIN` stays 2), but worth noting in the table.
- **`shared_lock` import path:** `shared_lock.lock_file_live` lives in [shared_lock.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/shared_lock.py#L295), whereas [snap_wasm.py](file:///C:/Users/anita/projects/maps/trainworld/tools/snap_wasm.py#L29-L31) only puts `trainworld/tools` on `sys.path`; add `trainworld/pipeline` to `sys.path` before importing it.
- **Test guard in `endLanding`:** [landings.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/landings.test.mjs#L32-L52) runs `runLandingRound` -> `endLanding` under `TW_TEST_ROOT`; skip spawning `snap_wasm.py prebuild` in [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1235-L1238) when `TW_TEST_ROOT` or `TW_NO_BOARD` is set (or `snap_wasm.py` is absent under `maps`).
- **`corridor_file.mjs` working directory on reuse:** [snap_wasm.py](file:///C:/Users/anita/projects/maps/trainworld/tools/snap_wasm.py#L165) currently calls `os.chdir(app_dir)` *after* the `--if-light` early return (`:161-164`); pass `cwd=app_dir` (or chdir earlier) so `../tools/corridor_file.mjs` resolves on both already-full and store-hit exits.

6. goals: none further away
[T-7081](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1166-L1168) carries no `{goal:...}` head tag, and no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is affected by build-tooling caching of identical WASM outputs.

CHECK: PASS WITH FIXES
