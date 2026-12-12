VERDICT: simplest
Probe-only step 1 in [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L27-L90) with all prints removed before reporting (`git diff` empty) is the simplest way to avoid building the wrong fix. In code, skipping or moving the return fill changes the `ran` sets read by [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L332), [loops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L473), [passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L444), and [mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L68); `keep_backs` ([perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L700-L716)) leaves failing stored returns intact for the fill loop, and the fill loop ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L51-L77)) already searches each line at most once.

2. edit time ok
No production code is kept. The temporary `eprintln!` probe is gated on `load == true` inside `reload_with` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L27)), so it never runs on edits or `reload()` (`load == false`, [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L24)), and is deleted before reporting.

3. derived state: none
No fields, caches, or persisted data are added or modified.

4. visible: as asked
No production change and no `progress::step` calls added (uses `eprintln!` only, removed before the report).

4b. limits: ok
All stop rules in [T-6210-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6210-plan.md#L91-L104) compare mended/broken lists and line digests against master in the same session, or use relative shares ("at least half of the step/fill"); none use a fixed speed or memory number. `T6179_SECS=900` is only the hang-guard timeout in [load_timing_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/load_timing_tests.rs#L49-L56), which asserts no time. No penalty, rule, or test limit is removed.

5. gaps: none
- **Readers verified by `git grep`:** `reload_with` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L18), `:24`, [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L173)), `CycleInput::on_track` production callers ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L69), `:278`, `:310`, `:791`, [passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L405), [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1751), [mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L195), [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L71)), `keep_backs`, `migrate_runs`, and all four `ran` consumers match the plan's table.
- **Done command & fixture:** `t6179_day324_loads_in_time` ([load_timing_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/load_timing_tests.rs#L53-L77)) prints mended/broken lists and per-line digests, and its day-324 fixture exists at `artifacts/trainworld/scratch/t6179/fetched/trainsworld-game-day-324.save`. The optional Korea `--save` flag is supported by [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L867-L877) and used in [runs.ps1](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6274/runs.ps1#L9). (Minor note: on PowerShell, set `$env:T6179_SECS='900'` rather than bash-style `T6179_SECS=900 ...`, though the test's 600 s default already suffices.)
- **Breakage & edit pricing:** Nothing moved, deleted, or added after an edit.

CHECK: PASS
