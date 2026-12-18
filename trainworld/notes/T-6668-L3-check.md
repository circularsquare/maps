VERDICT: simplest
- Deletion of `legacy_ends` / D6 across sim, app, i18n, and docs, folding `mend_one`'s loop-only branch into one path and making `LLT1` read-only (`ro`) without a save-level bump ([save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L407), [save/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/tests.rs#L66)).

2. edit time ok
- Pure deletions: route search drops the per-layer `legacy` check ([net/cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L728-L735), [net/cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L869-L873)) and load mend runs at most one trial instead of up to four ([wasm/turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L604-L642)).

3. derived state: none
- Removes `Network.line_legacy_ends` (maintained by `runs::legacy_kept` on line writes) and `MendOut.legacy` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1222), [net/edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L515), [wasm/mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L15)).

4. visible: as asked
- Matches Anita's 12-15 pick (D6 goes), 12-17 2% bar (`a-2026-12-17-53`), and the orchestrator's call on 0.5.0.1–0.5.0.3 saves (load broken, no extra crossover attempt). No new player text; three i18n keys dropped ([ToolNotes.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L253), [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L886-L888)).

4b. limits: ok
- No fixed speed or memory number; Helsinki L30 stop rule compares against master's verdict. Removes rule D6 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L173)) and names what it held up (7 of 1,053 running lines on 0.4.x held saves, now loading broken until room is made or T-6931's fixes land).

5. gaps: two small fixes needed (all other readers, done commands, held-saves stop rule, `LLT1` `ro` decoding, and docs match the code):
- **Missing callers of `lay_line` and `write_cycle_runs` in Readers and Production files:** changing `write_cycle_runs` (dropping `ends`) and `lay_line` (`ends` -> `force: bool`) also touches [wasm/crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1478) (`lay_line`), [wasm/crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1697) (`write_cycle_runs`), [wasm/crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L2046) (`lay_line`), [wasm/stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1571) (`lay_line`), [wasm/saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L230) (`write_cycle_runs`), and [wasm/mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L328) (`cycle_line` calling `lay_line`). Add these to Readers and Production files.
- **`t6392_migration_keeps_partner_when_neither_run_serves_a_stop` will fail its I1 assert if only `legacy_ends` is removed:** [T-6668-plan-L3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6668-plan-L3.md#L146-L147) says it "loses its legacy ends line and must pass as is", but [runs_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs_tests.rs#L290-L317) builds a straight `corridor(4, ...)` with no terminal crossovers (simulating a pre-cycle save before `mend_old_cycles`) and asserts `net.line_breaks(l).is_empty()` at `:316`. Without `legacy_ends`, `line_gap` ([invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L215)) will report an I1 break at `east`. Fix the plan to either assert `!net.stops_off_path(l)` (the I2 check this test is about, pre-mend) or add terminal crossovers to its fixture.

6. goal T8 still untrue: removes 1 rule (D6), still short of 30% fewer than 118; held by the other `{goal:T8}` tasks in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md).
goals: none further away
- Track 3 becomes truer (no v0.4 turning exception left on old saves); no refusal or rollback is added (Track 4, Track 9 untouched).

CHECK: PASS WITH FIXES
