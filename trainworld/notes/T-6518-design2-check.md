VERDICT: simplest
- Deleting the `WithPushes` load conversion in [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L230-L301), `ramped_ends` ([ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L370-L389)), `opened`/`loose_reach` in `opened_spreads` ([ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L393-L480)), `SpreadPlan::opened` ([ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L307-L323)), `within_full_spread` ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1516)), and dead `Issue::StationThroatRoom` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1053)) is pure deletion and avoids a third stage of load-time repair on level 73–86 saves.
- Rails draw as saved by construction (`Rail::off_at` sums own + stored ramps + stored pushes, [drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L155-L164)); landing before T-6576 L1 also avoids putting `holds_own_shift` inside master's load re-solve.

2. edit time ok
- No edit-time code is added ([reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L127) keeps master's inline carry with a 2-tuple, and `opened_spreads` drops its `opened` map and `within_full_spread` checks).
- Loading level 73–86 saves gets faster: `ends_push_free` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L148-L151)) no longer runs on them at all.

3. derived state: none
- Removes `EndsState::WithPushes` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1472), [decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L58-L64)) and the load-time push/ramp repair; adds no new derived state.

4. visible: old saves (below level 87) keep leftover kinks where a station was deleted in an older build instead of straightening them on load (already flagged in `a-2026-12-15-13`), and until T-6576 landing 1 lands, editing or deleting a station next to a saved carry-on ramp in an old save can leave a step or gap at that joint (master-only, not published).
- Otherwise as asked: level 73–86 saves move no track on load, and the unreachable `"Too close to a station for its tracks to come back together."` string ([en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L1229)) is removed.

4b. limits: ok
- No fixed speed or memory stop rules.
- Drops unreachable `Issue::StationThroatRoom` (only mapped when `validate == true` at [ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L319), while load passed `false`) and intentionally changes `t6070_old_station_ends_lose_the_push_on_load` ([spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L3944-L4264)) cases 1, 2, 5, 6, 7, 8 to match the keep-as-saved rule; the plan explicitly names T-6070's load re-solve and deleted-station stub straightening as what those assertions held up.

5. gaps: two small fixes needed so the tree compiles and passes `gates.mjs`:
- **[track-rules.md](file:///C:/Users/anita/projects/maps/.tw-trees/t6518/trainworld/docs/track-rules.md#L77-L82):** the `t6518` tree's R59 currently lists `carry_spread_ops`, `world/load.rs` `ends_push_free`, and `t6070_old_station_ends_lose_the_push_on_load` — all three become stale/missing under `design2.md` (which drops `carry_spread_ops`, removes load carry, and renames the test to `t6070_old_station_ends_keep_their_ramps_on_load`), which will fail `track-rules.mjs` inside `gates.mjs`. Remove `carry_spread_ops` and `ends_push_free` from R59 and move the renamed test to R8 (or R4).
- **[spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L4037):** case 1 asserts `assert_eq!(dec.ends_state, EndsState::WithPushes)`, which must be updated to `EndsState::PushFree` (or `Stored` if renamed) when `WithPushes` is folded; also clean up the `WithPushes` comment at [ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L31) and unused `SpreadPlan`/`HashSet` imports at [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L194-L196).
- All other readers (`ramped_ends`, `opened_spreads`, `SpreadPlan::opened`, `within_full_spread`, `StationThroatRoom`/`stationThroatRoom`, `PUSHFREE_LEVEL`), the done command (including `held-saves.mjs`), fixtures, and downstream scope changes for T-6576 L1 and T-6625 check out; no edit pricing path is touched.

6. Goals:
- goal T1 still untrue: holds for old-save loads after this plan (level 73–86 keep every ramp and push byte-for-byte); still held by T-6576 (new track off station curve), T-6577 (station edits/Construct re-fit other stations), T-6578 (platform changes close gaps), T-6580 (linked singles follow live), T-6610, and T-6611.
- goal T4 still untrue: removes dead `StationThroatRoom`; still held by T-6576 (`StationCurve` E29), T-6534, T-6579, T-6497, and T-6492.
- goals: none further away (per Anita's 12-14 rule, old saves test conversion only, and T-6576 landing 1 lands before the next publish to handle subsequent station edits on old saves).

CHECK: PASS WITH FIXES
