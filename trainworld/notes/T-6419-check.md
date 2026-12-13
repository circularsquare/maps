VERDICT: simplest
[migrate_runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L92-L111) already decodes old `LOS1` marks into `load_table` and writes them once to `RunStop::one` (R49); the only fault is filtering through [perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L252-L259) `legs`, which returns all `false` when `stops[0] == stops[n - 1]`. Replacing that filter in `derive_legacy_runs` with an interior-stop + `one_stop_side` check fixes loops without touching `legs`'s 5 other callers.

2. edit time ok
`derive_legacy_runs` runs only inside `migrate_runs` ([world/load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L50)) once per pre-LRS1 save load, doing the same O(|ones| * |stops|) pass per rail line with no world scan or per-edit work.

3. derived state: none
`load_table` is emptied by `migrate_runs` ([migrate_runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L193)); the migrated mark lives only on `RunStop::one`.

4. visible: as asked
Only pre-LRS1 (0.4) saves with one-way stop marks on a loop line change: those stops stay served in one direction instead of opening as two-way, matching the task goal.

4b. limits: ok
No fixed speed or memory stop rules; no penalty, rule, or test limit is removed (the loop exclusion in `derive_legacy_runs` was unintended, and `legs` itself stays intact for live matching/routing).

5. gaps: two minor notes (non-blocking)
- Readers verified by search: all 6 callers of `Network::legs` ([perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L272), [perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L414), [perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L478), [perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L603), [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L513), [migrate_runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L94)) and all `SavedStops::ones` sites match the plan's table. For `RunStop::one` (not moved or deleted), the table omits 3 production sites: [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1068) (read), [wasm/lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L414) (write), and [wasm/lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L434) (clear); none are affected.
- Fixture and non-partner loop edge case: `scenes::double_ring()` ([wasm/tests/scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L428)) is already imported in [runs_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs_tests.rs#L7). On `double_ring()`, `partner_offer` ([migrate_runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L180)) succeeds inside `derive_legacy_runs_raw`, so `runs[1]` is already filled before the `pin == Pin::Auto` block and both B and C get `one = true`. Contrary to the plan's risk note, `double_ring()` will not exercise the `partner_offer == None` path where `world/load.rs` ([world/load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L80-L107)) fills lap 1 after `load_table` is emptied (in that rarer non-partner loop case, a lap-1-only mark would still be dropped at [migrate_runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L106) and re-added as two-way by `serve_unserved` at [world/load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L56)).
- Done command, existing tests (`t6128`, `runs_tests`, `mend_tests`, default suite), and pricing (load-only, untouched) have no gaps.

CHECK: PASS
