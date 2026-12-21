VERDICT: simplest
- Dropping routed rows with `window[1] - window[0] <= SAME_S` once in `line_polylines_by` ([polylines.rs:1147](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1147)) before `cut_rows`—matching `end_walk` ([polylines.rs:204-218](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L204-L218)) and `alt_ends` ([polylines.rs:1133](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1133))—fixes `stroke_groups`, `STROKE_VS`/`ACROSS_GLSL`, `drawnEnd`, `joinGapPx`, and picking at the single source instead of patching `drawnEnd` with a `readAcross` fallback.
- Simplifying `consecutive_rows` ([polylines.rs:928-930](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L928-L930)) and `consecutiveRows` ([railPolylines.ts:260-263](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/railPolylines.ts#L260-L263)) to same `run` and `branch` is valid because `line_polylines_by` emits every chain contiguously in travel order and assigns a fresh `next_branch` to each off-spine turn stretch, terminal walk, and alt row ([polylines.rs:1061-1145](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1061-L1145)).

2. edit time ok
- Adds one linear `retain` over a single line's `routed` vector inside `line_polylines_by` ([polylines.rs:1147](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1147)) and removes two comparisons from `consecutive_rows`/`consecutiveRows`; `drawnJoinBreaks` only runs in dev/8800/`?invariants=1` sweeps via `clockInvariants.ts:44`.

3. derived state: none
- Line polylines are rebuilt per line from the network; no cached or synced state is added.

4. visible: as asked
- Removes stray off-track dots on non-East-West double track at node stations and quiets the I5 banner on the NYC `across` edits; no new player text or UI.

4b. limits: ok
- No fixed speed or memory stop rule, no removed penalty/rule/test limit, and 0 track-rule rows added or rewritten.

5. gaps: R37/E19 `MAX_TESTS = 5` overflow in `checks/track-rules.mjs`; minor edge in Step 6 `stop_stands_in`
- **Track-rules gate blocker:** `unnamedNewTests` ([track-rules.mjs:169-171](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L169-L171)) rejects any new `#[test]` in `sim/src/track/wasm/polylines_tests.rs` not listed in `docs/track-rules.md`, while both R37 ([track-rules.md:176](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L176)) and E19 ([track-rules.md:177](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L177)) already name 5 tests—the cap in `rowIssues` (`MAX_TESTS = 5`, [track-rules.mjs:9,110-111](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L9-L111)). Adding a new `#[test]` and naming it in R37 will fail `gates.mjs`; the plan must either name which existing R37/E19 test name it replaces in the Check column or put the regression inside an existing `polylines_tests.rs` test.
- **Minor Step 6 detail:** If a run's final stop lands on a trailing zero-length segment in `stop_stands_in` ([polylines.rs:1225](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1225)), there is no segment *past* it—it would need to pick the adjacent non-zero segment *before* it.
- **Verified ok by grep:** All readers of `consecutive_rows`, `consecutiveRows`, `ChainRow`, `viaEntry`, `appEntry`, `drawnJoinBreaks`, `HALF_GAP_M`, and `line_polylines` match the plan's table; `matchRunRows` ([networkLines.ts:195-198](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L195-L198)) handles a missing `spine[a]` safely via `spine[a]?.[0] ?? -1`; done command, fixtures, no new off-by-default mode, and no edit-pricing path touched are complete.

6. goals: none further away
- `T-7292` ([TASKS.md:945](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L945)) carries no goal tag in its head line. The plan advances L2 and L3 and introduces no refusal, rollback, or edit-undone path.

CHECK: PASS WITH FIXES
