VERDICT: simplest
1. Storing the right `shared_mid` once at row-sampling time in `sim` (`drawn.rs` + `polylines.rs`) instead of loosening the join check or repairing positions in `app` is the simplest model; `stroke_groups` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L874)) stays the single owner of pairing.

2. edit time ok
Checking a row's chain neighbours in `routed` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1110-L1124), already in travel order via `split_row_at` and `rejoin_lone`) and looking up their group via `drawn_by` is O(1) per row; no whole-world scan or extra pass.

3. derived state: none
`shared_mid` is already computed during polyline sampling ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L55)) with no new stored state to keep in sync after edits.

4. visible: as asked
Removes only the 2–3.5 px sideways jogs where a one-track row meets its own line's pair stroke (Classes A and A').

4b. limits: ok
Stop rule compares the tree against master in the same probe run (no fixed speed/memory threshold), removes no penalty/rule/test limit, and touches 0 track-rule rows.

5. gaps: three L1 sim gaps to fix in the plan before launch
- **Lone rows are not in `groups`:** the plan targets "where a non-pair stroke group is sampled (beside the `sample_mid` call)" ([T-7183-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7183-plan.md#L57-L59)), i.e. [polylines.rs:1135](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1135). Because `rejoin_lone` drops 1-member groups ([polylines.rs:853-855](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L853-L855)), lone rows (`drawn_by[i] == -1`, the primary Class A/A' case) are sampled only in the first loop ([polylines.rs:1122](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1122)) and drawn directly from `routed` by [networkLines.ts:1270](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1270) (and existing tests at [polylines_tests.rs:1217,1276](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines_tests.rs#L1217) inspect `routed(&all)`). Pass the per-end targets at both `sample_into::<LINE_PT_STRIDE>` calls (`:1122` and `:1135`) inside `line_polylines_by` ([polylines.rs:955](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L955), which `line_polylines_in` and `rows_after` wrap).
- **Mid-piece cut fade window (Class A'):** `SharedMid` and `shared_mid_with` ([drawn.rs:331-402](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L331-L402)) anchor `end_deltas` at piece ends `0.0` and `self.len()`, fading with `sc / fade` and `(ctx.len - sc) / fade`. On a sub-window `[lo, hi]` cut mid-piece by `cut_rows` (such as the planned 4-track 7 m cut test), an end target at `lo > 30 m` or `hi < len - 30 m` would get weight `0` and do nothing. Anchor and fade targeted ends at `[lo, hi]` over `SHARED_MID_FADE_M.min(hi - lo)` instead of `[0.0, self.len()]`.
- **Missing 30 m fade knots in `line_chainages`:** [drawn.rs:115-131](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L115-L131) only inserts fade knots when `self.has_end_fade(end)` is true, which is false for a 2-track rail at a 2-track joint and for any 3+ track rail. Insert the fade knot (`lo + fade` / `hi - fade`) whenever an end has a target, or straight pieces will linearly interpolate `shared_mid` across the whole row instead of fading over 30 m.
- Readers table, done command, fixtures, and existing tests (`t7147_pushed_apart_double_pairs_only_where_one_stroke_covers`, `t7147_station_single_pulls_to_the_double_it_meets`, `t7156_double_fades_to_zero_at_multi_track_joint`) otherwise check out.

6. goals: none further away
T-7183 has no goal tag in its head line ([TASKS.md:748](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L748)); it advances Lines 2 ("no gaps at joins", with remaining B/C gaps tracked by T-7188 and T-7189) and makes no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) less true.

CHECK: PASS WITH FIXES
