VERDICT: simplest

1. Simpler model: [T-7302-plan-L3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7302-plan-L3.md#L5-L49) removes the last remaining piece of the old line-shifting path (`shared_mid` in `drawn.rs` and `wasm/polylines.rs`, `DrawnLineRow.mid`, `a_rail_off` / `lineShiftPx` in `bandConstants.ts` and its readers, plus dead `railProfile`/`railOffsetsM` helpers and `lineSpreadPx`'s unused 4th arg) with no fallback kept.
   rule: A line stroke is drawn at its stored place, or on its own rail when it has none; no other code moves it sideways; exceptions: none.

2. edit time ok
   - Strictly less work per edit: [polylines.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7302/trainworld/sim/src/track/wasm/polylines.rs#L43-L61) drops `row_pair_targets`, `shared_mid_ctx`, `shared_mid_with`, and `line_chainages` fade knots, and shrinks `LINE_PT_STRIDE` from 7 to 6 (1/7 smaller polyline transfer). (Note: [T-7302-plan-L3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7302-plan-L3.md#L53) says each point loses a tangent, though [polylines.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7302/trainworld/sim/src/track/wasm/polylines.rs#L55) still computes `self.tangent(s, 1.0)` for `across`; it loses `shared_mid_ctx`'s end tangents and the per-point middle/ease math.)
   - App side drops `mid` unpacking/interpolation ([railPolylines.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7302/trainworld/app/src/workers/railPolylines.ts#L260-L261), [networkLines.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7302/trainworld/app/src/map/networkLines.ts#L437-L445)), shrinks `BAND_STRIDE` from 10 to 8 words (20 to 16 bytes/segment in [bandConstants.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7302/trainworld/app/src/map/bandConstants.ts#L30-L39)), removes `readRailOff` from [strokeLod.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7302/trainworld/app/src/map/strokeLod.ts#L209) `runBreak`, and drops `RAIL_OFF_RANGE_M * rawMPx` from `maxShift` in [pick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7302/trainworld/app/src/map/pick.ts#L180).

3. derived state: none
   - Removes derived state (`shared_mid`, `DrawnLineRow.mid`, `a_rail_off`) and adds none.

4. visible: as asked
   - Once places have arrived, [networkLines.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7302/trainworld/app/src/map/networkLines.ts#L890) already passes `places ? undefined : wp.mid` (including when "Lines side by side" is off), so nothing changes for placed lines on doubles, singles, or crossovers. Only unplaced lines (first seconds after opening a save, a newly made line, or failed layout) sit on their own rail instead of pulling toward a double's middle, settled 12-27; the R38 rule trim waits for Anita before landing ([T-7302-plan-L3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7302-plan-L3.md#L15-L25)).

5. limits: ok
   - No fixed speed/memory numbers in stop rules (`edit-work.mjs` compares against master in the same run; 1 cm is a geometric tolerance for dropped fade knots).
   - Rewritten R38 ("Each track draws at its true offset, one width per view, zoom and kind.") is 14 words (<= 30 limit in `checks/track-rules.mjs`). Removed rule clause and pull-only tests are named with what they held up.

6. gaps:
   - **Missed `p[6]` reader in `polylines_tests.rs`:** `t7147_pushed_apart_double_pairs_only_where_one_stroke_covers` ([polylines_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7302/trainworld/sim/src/track/wasm/polylines_tests.rs#L567-L628), line 620 `p[6]`) reads `shared_mid` and will panic when `LINE_PT_STRIDE` becomes 6. Add it to the Kept list ([T-7302-plan-L3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7302-plan-L3.md#L47)) and Production files ([T-7302-plan-L3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7302-plan-L3.md#L59)), dropping only its `p[6]` pull assert while keeping its E19 pairing and `saw_wide` checks.
   - **R38 test cell count:** [T-7302-plan-L3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7302-plan-L3.md#L25) says R38's test cell "loses the seven tests below", but [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L183) only lists five `polylines_tests.rs` tests and only **four** are deleted (`t7147_off_centre_double_draws_on_its_middle` is kept; the three `t7183_*` helpers are not named in R38). Clarify so `t7147_off_centre_double_draws_on_its_middle` stays in R38.
   - **`bandConstants.test.ts` & `oneWayMarks.ts`:** [bandConstants.test.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7302/trainworld/app/src/map/bandConstants.test.ts#L121-L136) asserts the verbatim `oneWayMarks.ts` `lineShiftPx` and `loneW = lineWidthEased(...)` strings (and line 100 asserts `BAND_STRIDE === 10`); dropping `lineShiftPx` in [oneWayMarks.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7302/trainworld/app/src/map/oneWayMarks.ts#L475-L477) also leaves `loneW`, `extra`, `u_sel_line`, `u_ease`, and `u_place_closed` unused there. Note line 121-136 in Deletes alongside the rail offset lines.
   - **Verified ok:** all other readers of `shared_mid`, `LINE_PT_STRIDE`, `lineShiftPx`, `a_rail_off`, `railProfile`/`railOffsetsM`, and `lineGrowth` match `.tw-trees/t7302`; all scripts (`edit-work.mjs`, `t4153-net.mjs`, `incremental-strokes.mjs`, `track-rules.mjs`) and `trainsworld-helsinki-day-121.save` exist; all worker commands fit [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L207-L381) for Claude Opus; no new tests are added. (Launch brief must allow Step 0, the Helsinki pre/post-places pair, and `edit-work.mjs` by name per [T-7302-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7302-plan.md#L239); Step 0 establishes master's baseline for `t4153-net.mjs` and `incremental-strokes.mjs` before editing.)

## Goals

goal L3: true after this plan (removes the last non-overlap sideways pull; ask Anita with L3's sentence in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L37) before marking achieved).

goals: none further away

CHECK: PASS WITH FIXES
