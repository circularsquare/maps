VERDICT: simplest
Reading `(r.cost_after - r.built_after).max(0.0)` from the `construct_quote` trial already run in [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L556-L566) and [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1451-L1465) deletes the second calculation and kind-exclusion list in [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L197-L204) and keeps the switched-off figure on the same quote as the total.

2. edit time risk: in the no-trial branches of `blueprint_quote` (`ops.is_empty()` and refused), calling `blueprint_cost()` runs `total_and_built_cost()` (a whole-network scan over every edge, node, crossing, passage and bus line) on every edit while the Build tab is open with nothing to construct; use the O(1) cached `kept.costs` instead.
- Today [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L548) returns `vec![]` immediately when `ops.is_empty()`, while `blueprint_cost()` ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L532-L535)) calls `total_and_built_cost()` ([costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L346-L411), `Scan::TotalCost`).
- `useBlueprintQuote()` ([quotes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/quotes.ts#L149-L155)) queries `blueprintQuote` after every world version change whenever the Build tab is mounted, including when there is no active blueprint.
- Fix: in the `ops.is_empty()` and refused branches of `blueprint_quote`, compute unbuilt value via `self.kept_now(); let [t, b] = self.kept.costs(&self.w); (t - b).max(0.0)` (already cached by `self.gen` in [kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L1481-L1493) and synced by `a.costs()` in [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L713) and [incremental-state-rows.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/incremental-state-rows.mjs#L358-L364)).

3. derived state: none
The switched-off figure travels inside `BlueprintQuote` alongside `items` and `estimate` in [quotes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/quotes.ts#L13-L81); nothing is stored or repaired after edits.

4. visible: as asked
Only the `$X disabled` figure in [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L197-L204) is corrected (also covering `held_refund`, floored credits, and the brief pending-quote mismatch); no text, total, charge, or row changes.

4b. limits: ok
No fixed speed or memory numbers in the stop rule ([T-7342-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7342-plan.md#L86)), no penalty/rule/test limit removed, and 0 track rule rows added, removed, or reworded.

5. gaps: none
- Readers verified by `git grep`: every caller of `TrackApi::blueprint_cost_items` ([clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L104), [incremental-state-rows.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/incremental-state-rows.mjs#L362), [edit_fuzz.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/edit_fuzz.rs#L504), and all Rust test callers including T-7329's [reach_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7329/trainworld/sim/src/track/wasm/tests/reach_tests.rs#L754)), every raw reader of `blueprintQuote` ([quotes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/quotes.ts#L65-L78), [t1270-terrain.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t1270-terrain.mjs#L105-L106), [t3196-download-stall.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3196-download-stall.mjs#L57-L60) and [t3196-download-stall.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3196-download-stall.mjs#L98-L102)), `useBlueprintQuote` ([Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L152)), `OffCost` ([Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L175)), and `blueprintCost` matches the plan's section 4 table.
- Done command covers `agent_cargo.py test` (which runs `check` across bins including `edit_fuzz.rs`, [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L6-L8)), `agent_cargo.py wasm`, app typecheck, `incremental-state-rows.mjs`, `gates.mjs --change fix`, and one game run. No new setting/mode, no post-edit pricing/charging step added.

6. No goal tag on T-7342 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L708-L710)).
goals: none further away
No new refusals, no track/routing/drawing changes, and with the item 2 `kept.costs` fix no whole-save scan is added to edits.

CHECK: PASS WITH FIXES
