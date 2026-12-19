VERDICT: simplest
Reuses `route_faults` ([gap.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6517/trainworld/sim/src/track/wasm/gap.rs#L529-L606)), `routeFaults.ts`, and `RouteMarks` on demand from current track with no stored mark state and no edit-path coupling (automatic crossover removal is deferred to a separate landing pending Anita's goal call).

2. edit time risk: [gap.rs:531-533](file:///C:/Users/anita/projects/maps/.tw-trees/t6517/trainworld/sim/src/track/wasm/gap.rs#L531-L533) unconditionally allocates `NodeJoins::new(net)` (`vec![None; net.node_count()]`) and two `Parts::new(net, ..)` (`vec![0; net.track_id_count()]`) on every `route_faults` call. Because `startRouteFaults` will now query `route_faults` on every `world.version` while any working line is selected, this turns a rare broken-line allocation into O(save size) work on every edit even when the line has no crossovers or reversals (and never uses `Parts`). Fix: initialize `rail_parts`, `tram_parts`, and `joins` lazily only when a line enters the broken/refused path or actually has a crossover/reversal to walk (and do not fall back to a full edge scan if `net.grid.in_box` returns `None`).

3. derived state: none
Reasons 4 and 5 are computed on demand per `world.version` in `route_faults` ([gap.rs:529](file:///C:/Users/anita/projects/maps/.tw-trees/t6517/trainworld/sim/src/track/wasm/gap.rs#L529)), with no stored fields.

4. visible: as asked
Matches Anita's 12-14 choice of option 2 and the wording in [loose-ends-design-2026-12-14.md:122-135](file:///C:/Users/anita/projects/maps/trainworld/notes/loose-ends-design-2026-12-14.md#L122-L135); the deferred crossover removal is less than asked (to keep Track 1 and Track 2), not extra UI.

4b. limits: ok
The timing stop rule compares `routeFaults` against `markerTiers` in the same run (no fixed speed or memory number); no penalties, rules, or test limits are removed; 0 track rule rows are added or rewritten ([T-6516-plan.md:44,103-104,127-128](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6516-plan.md#L44)).

5. gaps:
- Missed reader at [routeFaults.ts:117](file:///C:/Users/anita/projects/maps/.tw-trees/t6517/trainworld/app/src/game/routeFaults.ts#L117) (plan's table at [T-6516-plan.md:65](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6516-plan.md#L65) lists only `:121, :123`): `const line = open ? refused?.line ?? null : markedLine.value;` drops `markedLine.value` while the Issues panel is open (`troubleOpen.value`), because previously the `open` batch covered every broken line. Fix: keep `markedLine.value` when `open` is true (e.g. `const line = refused?.line ?? markedLine.value;`); `TroubleList.tsx:75` and `LineInspector.tsx:869` already gate on `st.status === "broken"`. All other readers in the table match code search.
- Fixture/game-run detail ([T-6516-plan.md:119-123,133-134](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6516-plan.md#L119-L123)): Test 1 clears track 1's join at the shared node `M` of `scenes::chain_with_tracks` ([scenes.rs:521-531](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L521-L531)), so the two ends are 0 m apart and `add_route` directly between those two ends has zero length; Test 2 should span across `M` (or test a short gap between two nodes), and the Done `play.mjs` run ("lay test 1's shape") needs a player-laid gap shape since `unjoin` is test-only.
- Done command, no-off-by-default-setting, and no-edit-pricing checks are otherwise complete.

6. No `{goal:...}` tags on T-6516 ([TASKS.md:906](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L906)); goals: none further away.
Automatic crossover removal (which would make Track 1 and Track 2 less true) is explicitly excluded from this landing and gated on asking Anita.

CHECK: PASS WITH FIXES
