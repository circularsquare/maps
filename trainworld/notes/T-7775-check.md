VERDICT: simplest

1. **Simplicity & rule**: Landing A deletes the second test suite and its loop; Landing B deletes ~500 lines of warm-seed copy/hard-link/staging/reader machinery and replaces it with six fixed build folders behind a junction, leaving no second model in the codebase (parking of old trees' `sim/target` is named as a follow-up once old trees are gone).
   `rule: rustc always builds in one of six fixed folders behind a tree junction, runs one test suite per run (demand when needed, else plain), and skips wasm when already built from this sim/; exceptions: main tree keeps its own target (keep: its path never changes), wasm --demand/--all always rebuilds (keep: explicit override).`

2. **Edit time**: `edit time ok` (tooling-only; no game code in `sim/src/` or `app/src/` changes).

3. **Derived state**: `derived state: .tw-trees/_build/<i>/last (which tree last built in folder i); must be cleared before switching trees and written only after touch_crate_roots / build completion so a killed switch cannot leave stale last.` (Recomputing is not possible from Cargo's `target/`, and touching roots on every same-tree repeat would force unnecessary recompiles.)

4. **Visible**: `visible: as asked` (no player-visible text or shipped-game changes).

5. **Limits**: `limits: ok` (probe checks junction path and unit reuse; proof uses the `.o` hard-link reuse ratio >80% and compares cold vs. warm medians in the same run; no track rules or refusals changed).

6. **Gaps**: `gaps: 7 fixes needed across Landings A and B (below).`

### Landing A — PASS WITH FIXES
- **No silent loss on track tests**: Every `not(feature = "demand")` in `sim/src/` is `wasm32`-only: [heap.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/heap.rs#L173) (behind `#[cfg(target_arch = "wasm32")]` in [lib.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/lib.rs#L20)) and [wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L291-L382). All `#[cfg(feature = "demand")]` blocks in track tests ([fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs#L433), [streets/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/streets/tests.rs#L41), [regional_water_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/regional_water_tests.rs#L3), [water_gap_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/water_gap_tests.rs#L217)) only add tests/assertions, and `Cargo.toml` has no other deps affected by `serde`/`serde_json` ([Cargo.toml](file:///C:/Users/anita/projects/maps/trainworld/sim/Cargo.toml#L18-L27)). Plain-feature compilation remains checked by `CHECKS[0]` (`["--all-targets"]`) in [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L98) during `--full` and landings.
- **Fix A1 (circular import)**: [snap_wasm.py](file:///C:/Users/anita/projects/maps/trainworld/tools/snap_wasm.py#L34) imports `from agent_cargo import touch_crate_roots` at top level. If `agent_cargo.py` imports `snap_wasm.INPUTS` at top level, running `snap_wasm.py` will raise a circular `ImportError`. Import `snap_wasm` lazily inside the `wasm` check, or move `INPUTS` to `agent_cargo.py` and import it in `snap_wasm.py`.

### Landing B — PASS WITH FIXES
- **Fix B1 (killed switch can silently test the previous tree's binary)**: The plan writes `last` before `touch_crate_roots` ([T-7775-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7775-plan.md#L66)). If killed between writing `last` and `os.utime` completing, `last` names the new tree while its `src/lib.rs` is still older than the prior tree's binary; the next run sees `last == self`, skips both the touch and the guard, and silently runs the other tree's test binary. Clear `last` before switching the junction, call `touch_crate_roots`, and write `last = <tree>` only after `touch_crate_roots` (or after the build succeeds).
- **Fix B2 (guard cannot see `figures`, `check`, or `cargo` passthrough)**: `compile_check` ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L734)) and `cargo` passthrough ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L1903)) use `subprocess.call` without capturing stderr; `_build_binary` for `figures` ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L1670-L1673)) uses `--message-format=json-render-diagnostics` with only stdout piped. Capture stderr (or check JSON `fresh: false` in `_build_binary`) so the guard covers them, and exempt non-building `cargo` verbs (`tree`, `metadata`) that never print `Compiling`/`Checking`.
- **Fix B3 (`compile_check` runs before/without `claim()`)**: [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L1814-L1824) runs `compile_check` before `claim()`. Clarify that `compile_check()` acquires and releases `build_folder()` itself rather than holding it across `claim()`.
- **Fix B4 (dangling junction after tree removal)**: When `agent-tree.mjs remove` deletes a tree, `<folder>/tree` becomes a dangling junction (`os.path.exists` is `False`, `os.path.lexists` is `True`). Use `os.path.lexists` before `os.rmdir` so recreating the junction does not fail.
- **Fix B5 (`disk.py#rust` locking)**: [disk.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/disk.py#L393-L414) must try `cores.os_lock` (non-blocking) on each `_build/<i>/lock` and skip locked folders so pruning never deletes incremental state of an active build.
- **Fix B6 (missing callers & worker allowlist)**:
  - [test_codex_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_codex_agent.py#L148) asserts `"warm-seed"` is in codex's forbidden rules (built from `worker_allowlist.AGENT_CARGO_REFUSED`); update it (and add `test_codex_agent.py` + `test_worktrees.py` to Production files).
  - [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L1648) (`resolve_tree_dir`) rejects `"_seed"` and should also reject `"_build"`.
  - Workers are forbidden from raw `cargo` and `agent_cargo.py --tree <other>` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L22-L42)), so the raw-`cargo` probe (step 1) and any cross-tree proof must be run by the orchestrator or inside a temp-dir `unittest` (which `PY_MODULES` allows).
- **Verified safe**: `run_cargo_captured`'s corrupt-incremental retry already reads `CARGO_TARGET_DIR` ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L782), [L844-L852](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L844-L852)); `cores.os_lock` ([cores.py](file:///C:/Users/anita/projects/maps/cores.py#L328-L340)) frees on process kill and Python's non-inheritable FDs prevent child leakage; `twpaths.refusal` ([twpaths.py](file:///C:/Users/anita/projects/maps/trainworld/tools/twpaths.py#L282)) allows `os.rmdir` on `<folder>/tree` once `_build/` is in `twpaths.writable()`.

### Saved minutes check (`artifacts/trainworld/scratch/t7775/`)
- Only the analysis scripts (`collect.py`, `an.py`, `an7.py`, `fin.py`) are in `artifacts/trainworld/scratch/t7775/` (no cached `recs.json` or raw logs to re-check). From the scripts' formulas and the plan's numbers:
  - Change 1 (~275 min/day): `an7.py:33` (`len(cold) * (mean(cold) - mean(warm)) / 3.03`) matches the plan's cold/warm table (`175` filtered test + `71` check + `22` WASM + `~7` full test = ~275 min/day). Caveat: assumes cross-tree switches compile as fast as same-tree warm rebuilds (slightly optimistic, though `round-bench` 1.2 min and main WASM 2.3 min support it).
  - Change 2 (~130 min/day): landings' 22% of 758 min / 3.03 d = 55 min/day (~56) + agents' 74 min/day.
  - Change 3 (~24 min/day): 73 min / 3.03 d = 24.1 min/day.

### Goals
- No `GOALS.md` goal is in T-7775's head tag (`{L:landings}`). Task goal ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L802)) is met at the median (~2.9 min vs. ~3 min) after both landings.
- `goals: none further away`.

## Fixes taken into the plan
Landing A is notes/T-7775-plan.md; landing B is now its own plan, notes/T-7947-plan.md.
- **A1: taken.** `snap_wasm.py` line 34 imports `agent_cargo` at the top; the list is imported inside the `wasm` check.
- **B1: taken, and the switch changed.** `last` is deleted first and written last. Between them the switch deletes cargo's `.fingerprint/trainworld-sim-*` folders instead of touching source files, so nothing rests on file times. A test on real cargo cuts the switch short after each step.
- **B2: right about the guard, which is gone.** Without those folders cargo has to compile, so no output needs reading. `cargo` passthrough no longer uses the build folders at all: its programs are run after the lock is gone (`frontier.py`).
- **B3: taken.** `compile_check` takes and gives back a folder by itself, before `claim()`. Found with it: it also runs before `win_pin.tie()`, so a killed check left cargo running. The tie now comes before the lock.
- **B4: taken, without `lexists`:** `os.rmdir`, passing over `FileNotFoundError`, removes a dangling junction too.
- **B5: taken.** After T-7938, which changes `disk.py` too.
- **B6: taken but for one part.** `resolve_tree_dir` needn't name `_build`: it already refuses a folder without `.git`. The two test files are in the list. The probe is a temp-folder unittest the builder runs; the command is in the plan.
- **The estimate's caveat** (a switch as fast as a later build in one tree) is in T-7947's plan.

CHECK: PASS WITH FIXES
