VERDICT: simplest
Track share becomes a one-line function of the already-stored track count (`SINGLE_TRACK_COST + TRACK_SHARE_PER * (n - 1)`, `0.0` for `n == 0`), removing the `ways` parameter across sim and app and folding the three duplicate `tracks == 1` branches in [cost.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/cost.rs#L661-L712) onto `tracks_share(tracks)`.

2. edit time ok
`edge_share` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L265-L268)), `built_share` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L303-L310)), and `passing_quote` ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L189)) all drop `recs.ways(self.right_hand)` (saving a `Vec<u8>` allocation per call) and do O(1) arithmetic; no new scans or whole-save work.

3. derived state: none
`edge_cost` ([derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L125), [edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L671-L709)) already exists and reprices on load/edit; way flips no longer move `edge_cost`.

4. visible: as asked
Matches Anita's `0.2 + 0.4n` direction-independent rule ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L724-L727)); single and double stay bit-identical, upkeep follows the same share as today ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L661), [regionRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionRules.ts#L170)), and old-save two-double quads remain two pieces at `2.0x`.

4b. limits: ok
No fixed speed or memory numbers; removes the direction-dependent pricing rule and the T-4520 same-way-pair built-value lie, naming both.

5. gaps: 3 missed breaking Rust tests (would trip the plan's Stop rule) and 2 TS `noUnusedParameters`/`noUnusedLocals` breaks ([tsconfig.json](file:///C:/Users/anita/projects/maps/trainworld/app/tsconfig.json#L9-L10))
- [bundle_ways_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bundle_ways_tests.rs#L390-L408) `t6080_set_route_ways_lays_set_and_prices_by_ways`: line 408 asserts `cost_abab < cost_aabb`; under T-6317 they are equal.
- [quad_edit_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/quad_edit_tests.rs#L153-L164) `quad_preview_multiplier_and_price`: line 164 asserts `quad[1] / double[1]` is `2.2`; under T-6317 it is `1.8` (plan only checked `high_speed_quad_is_two_high_speed_doubles` in this file).
- [addtrack_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/addtrack_tests.rs#L273-L284) `t4085_built_double_takes_a_blueprint_track`: line 284 asserts adding a 3rd track to a built double previews `0.5 * before`; under T-6317 it is `0.4 * before`.
- [regionRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionRules.ts#L163-L189): dropping `rightHand` from `builtShare` leaves `rightHand` unused in `edgeUpkeepAt` (and `upkeepSharesFor`), failing `npm run check` unless `rightHand` is dropped there and at [regionMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionMoney.ts#L16-L57) and [clockWorked.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWorked.ts#L159) (or prefixed `_`).
- [trackPrice.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/trackPrice.ts#L9): dropping `rightHand.peek()` from `trackMult` leaves the `rightHand` import unused, failing `noUnusedLocals`.
- All other money/share readers (price, upkeep, built value, rebuilds, no-refund accounting, blueprint breakdown, toolbar/inspector displays), the done command, and fixtures match the codebase.

CHECK: PASS WITH FIXES
