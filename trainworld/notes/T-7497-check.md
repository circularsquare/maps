1.
VERDICT: simplest
Step 1 reuses the existing post-settle `mend_old_cycles` pass ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L366-L371), [mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L66-L97)) in ~10 lines with no parallel model or fallback, and defers the larger crossover-before-second-to-last-station change to Anita's answer. Settling joins first to delete the second pass was already tested and rejected in T-7426 ([ARCHIVE.md](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L62), [T-7426.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7426.md#L3-L34): 12 lines slower, Sandbox L1 +839 s).

2. edit time ok
Only old-save loading under `self.w.net.conns_old` changes ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L366-L371)); edits, trials, previews, and current-version saves are untouched.

3. derived state: none
`mend_old_cycles` returns a local `Vec<u32>` consumed immediately during `TrackApi::load` and dropped; no stored cache or table is added.

4. visible: as asked
Step 1 only makes previously stopped v0.4 lines run on load with no new UI, strings, or unasked crossovers; the deferred full version already asks Anita.

5. limits: ok
No fixed speed/memory stop rule, no removed penalty/refusal/test limit, and no added or rewritten track rule rows.

6. gaps: five fixes needed before launch
- **Mid-line crossover leak on retry:** Adding first-pass `tried` lines to `broken` (`link_broken`) in `self.mend_old_cycles(false, &broken)` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L369)) makes `dropped == true` for every retried line, pushing them into `partway` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L76-L81)) and upgrading them from `MidRun::Never` to `MidRun::OwnTrack` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L118)). That contradicts [T-7497-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7497-plan.md#L96) (mid-line crossovers are a separate change). Keep `broken` (dropped-link lines) separate from plain retried lines so only `broken` or `!stored_paths_run(l)` enters `partway`. (Callers of `mend_old_cycles` are only [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L328) and [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L369).)
- **Stale "confirm the comment still holds" instruction ([T-7497-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7497-plan.md#L42)):** Remove it — T-7426 already proved settling joins before `mend_old_cycles` regresses 12 lines ([ARCHIVE.md](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L62), [T-7426.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7426.md#L16-L34)).
- **New track test will fail `track-rules.mjs` ([T-7497-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7497-plan.md#L46-L50)):** [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs) is not in `UNKEYED` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154)), and R9, R13, R73, R80, D1 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L66-L145) already have 5 tests (`MAX_TESTS`). Either fold the case into an existing `#[test]` in `wasm/mend_tests.rs`, or name a rule row with fewer than 5 tests (or which named test it replaces).
- **Missing fixture or 2-run stop rule ([T-7497-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7497-plan.md#L46)):** Name a scene fixture to copy (e.g. `split_singles_scene` in [turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L1017)) or add `"if it doesn't reproduce in 2 runs, stop and report the shape you need"`.
- **Commands, allowlist, and master baseline ([T-7497-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7497-plan.md#L24), [T-7497-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7497-plan.md#L48)):**
  - A `t7497` worker cannot execute scripts in `artifacts/trainworld/scratch/t7494/` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L252-L253), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L332-L334)); tell it to copy the probe into its own scratch folder first.
  - Add `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` before `node trainworld/checks/held-saves.mjs`, add `node trainworld/checks/gates.mjs --change fix`, record master's current `held-saves.mjs` result (e.g. day 324's 5 lines in [T-7426.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7426.md#L38-L49)), and remove bare `perf_bench` from the worker's checks (refused bare by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L74-L88); per [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L191-L192), `perf_bench` is an orchestrator-launched Helium run under `bench_hold.ps1`).

## Goals
T-7497 has no goal tag in its head line ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L688)).

goals: none further away
No new refusal, rollback, track rule, or step-sized perf regression on normal loads/edits is introduced; retrying failed v0.4 lines after `settle_old_joins` moves Track 3 closer.

CHECK: PASS WITH FIXES
