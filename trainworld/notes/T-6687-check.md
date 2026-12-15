VERDICT: simplest
Reusing the existing `tw-sim-checked` stamp ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L95)) to skip redundant checks and adding `[profile.agent-quick]` (`opt-level = 0`) for named-test runs with automatic fallback via the existing `agent-cargo-runs.jsonl` log is the simplest model; no workspace split or hand-maintained slow-test list is needed.

2. edit time ok
Tooling and dev-only Cargo profile changes only; no game code, WASM, or edit-path code is touched.

3. derived state: none
`tw-sim-checked` already exists and hashes `sim/` before the run ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L637-L645)); `agent-quick` is Cargo's own build cache, not game-edit derived state.

4. visible: as asked
No player-facing code, text, figures, or shipped WASM changes.

4b. limits: stop rules compare against fixed numbers from an earlier run instead of master in the same run; check-reduction backstop is named.
- L1's stop rule ([T-6687-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6687-plan.md#L60-L61)) compares against the fixed `68 s` from `T-6687-measure.md`, and L2's stop rules ([T-6687-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6687-plan.md#L82-L84)) compare against `446 s` and L1's logged figure, rather than comparing against master / `--profile agent` in the same run (machine load varied: 14/14 cores were claimed during `b6687`). Fix: compare against a same-run baseline (L1: full `check` vs single-entry check on the same edit; L2: `--profile agent` vs `--profile agent-quick` on the same edit).
- L1 removes `CHECKS[1]` and `CHECKS[2]` from non-full `test` runs; the plan names what still holds them up (`agent_cargo.py check` before reporting via `checked`/`report_held`, plus landing's `test --full`).

5. gaps: five concrete gaps in L1/L2 wiring, readers, and tests.
- **`test_profile` cannot see `--save` or `--secs` (L2):** `parse_test_opts` puts `--save` and `--secs` into `test_env` (`T6179_SAVE`, `T6179_SECS`), not into `harness` or `key` ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L897-L912)). `test_profile` must also take `test_env`.
- **Missed seed readers in `agent-tree.mjs` (L2):** `keepSeed` ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L199-L256)) preserves `wasm32-unknown-unknown` from `oldDir` (:239-241) when replacing `_seed/target`, but does not preserve `agent-quick`; a removed tree that only ran `--full` will wipe `agent-quick` from the seed, and `seedFresh` ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L139-L144)) only checks `agent`, so `maybeWarmSeed` will not rebuild it. Update both in L2.
- **Missed "check first" instruction in `brief.py` (L1):** `brief.py` also tells sim/loading workers to run `agent_cargo.py check` before their first filtered test at [brief.py](file:///C:/Users/anita/projects/maps/trainworld/tools/brief.py#L407) ("Code written first: once your change compiles (agent_cargo.py check)..."), in addition to `TEST_LINE` (:34).
- **Missed breaking test (L2):** `test_main_filtered_run_never_stamps_tested` ([test_agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_agent_cargo.py#L262-L271)) asserts `["test", "t5418_"]` runs with `--profile agent`; L2 switches named runs to `--profile agent-quick`.
- **Other readers and done command:** Readers table omits `compile_check` mock in [test_worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_worker_allowlist.py#L712), `runs_log`/`read_runs`/`log_run` callers in [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L653-L654), [test_builder.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_builder.py#L383-L386), [test_gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_gemini_agent.py#L673-L719), and [test_worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_worker_allowlist.py#L653-L755) (safe if `log_run` adds optional kwargs), and `cargo_progress` callers in [test_progress.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_progress.py#L52-L68) (keep 0-arg default). For two-suite runs (`--demand`), sum per-suite `compile_s`/`run_s` rather than splitting on the first `Running` line alone. Add `test_brief.py`, `test_progress.py`, and `test_worker_allowlist.py` to L1's done command. (No new off-by-default game mode, so the switched-on full-suite rule does not apply.)

6. No goal tag in `T-6687`'s head line ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1061)).
goals: none further away
No game code, track rules, line rendering, runtime performance, or world/demand data is changed.

CHECK: PASS WITH FIXES
