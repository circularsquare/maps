VERDICT: simplest
Landing 1 is a pure deletion of R76 (`one_way_old_rings`, `MendOut.one_way`, `load_changes` kind 3, `ToolNotes.tsx` case 3, `toolNotes.changesOneWay`, and the R76 / E26 old-save doc lines) in [mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L119-L185), [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L309-L321), and [ToolNotes.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L241-L259). Splitting D6's update-retry and v0.4-turning removals into landings 2 and 3 keeps each landing focused.

2. edit time ok
Load-time only, and strictly removes work (`one_way_old_rings` and its `close_way` / `CycleInput::route` calls in [mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L149-L185)). No per-edit, trial, or preview path is touched.

3. derived state: none
Deletes `MendOut.one_way` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L15)) and adds no stored or derived state.

4. visible: as asked
Matches Candidate 7 ([proposals.md](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/track-rules-trim/proposals.md#L79-L88)) and her 12-15 yes ([asks-log.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/asks-log.jsonl#L1905)): on old saves only, a two-way ring with no return lap loads broken with its setting kept (E26) and appears under "lines stopped running" instead of being switched to One way. One string (`toolNotes.changesOneWay`) is dropped; no new player text.

4b. limits: ok
No fixed speed or memory stop rule. Removes R76 and E26's old-save clause ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L156), [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L204)) and explicitly names what R76 held up ([T-6668-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6668-plan.md#L157-L158)).

5. gaps: `close_way` visibility after T-6544; redundant `old_rule` in `mend_old_cycles`; `load_stopped` assert in `loop_way_tests.rs`
- **`close_way` visibility ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L34)):** The plan makes `close_way` private (`fn`) while ordering landing 1 after T-6544 ([T-6668-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6668-plan.md#L45), [T-6668-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6668-plan.md#L115-L118)). T-6544 adds a caller of `close_way` in `wasm/route_search.rs` `turn_data` ([T-6544-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6544-plan.md#L7), [route_search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L95)), so making it private will break compilation once T-6544 lands; keep `pub(super)` (and drop `lines.rs` from landing 1 if `route_search.rs` calls it).
- **Redundant `old_rule` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L132-L136)):** Once `old` is deleted, `old_rule || fails` collapses to `fails || open_lap(l) || dropped` (since `lenient && fails && ...` implies `fails`); drop `old_rule` rather than keeping a dead disjunct.
- **Test expectation ([loop_way_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/loop_way_tests.rs#L56-L61)):** At `OLD_CYCLES`, `ran_under_saved_rules` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L74)) counts the ring as previously running (`cycle_lenient && no_return`), so `old.load_stopped()` becomes `vec![l]` (and `old.load_changes()` becomes `[0, l, 0]`), flipping the existing `old.load_stopped().is_empty()` assert at line 58 (whereas `LOOPS_LEVEL - 1` keeps `load_stopped().is_empty()`).
- All other readers (`one_way_old_rings`, `MendOut.one_way`, `load_changes`, `toolNotes.changesOneWay`, R76/E26 docs), done commands (all in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py)), `l10n.mjs drop` ([l10n.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/l10n.mjs#L5)), and `held-saves.mjs` ([held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L3)) check out; no edit pricing path is touched.

6. goal T8 still untrue: removes R76 and E26's old-save clause (2 rules toward the 30% cut from 118 in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L16)); held by landings 2-3 (D6) and the other `{goal:T8}` tasks ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L920-L941))
goals: none further away

CHECK: PASS WITH FIXES
