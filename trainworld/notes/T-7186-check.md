VERDICT: simplest
Relaxing the two sim refusals in [passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L34-L44) (`passing_candidate`) and [addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L228-L231) (`fits`) and dropping the duplicated `ctx.oneTrack` guard in [upgradeRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/upgradeRules.ts#L122-L125) lets the existing `passing_sides`, `station_add_ops`, `passing_platforms`, `outer_plat_ops`, `station_one`, and `station_passing_state` machinery handle one-way single-track stations with no new state or second code path.

2. edit time ok
Two O(1) predicates change (`passing_candidate`, `fits`). In [CrowdingUpgrades.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/CrowdingUpgrades.tsx#L208-L219), `mayNeed(UPGRADE.passing)` now includes one-track stations when opening the crowding panel (one batch `upgradeCosts` query, same as other rail lines). No whole-world scan, skipped cache, or per-edit save work.

3. derived state: none
`station_one` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L177-L197)) and `station_passing_state` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1142-L1165)) are already derived from platforms and tracks; no new state is added.

4. visible: as asked
Matches Anita's `a-2026-12-19-60` ("allow passing tracks at one way"): Passing tracks is offered on one-way single-track stations, lays one same-way track and platform, and lets stopping lines step aside for expresses. No new controls or player text.

4b. limits: ok
No fixed speed/memory stop rules; no penalties, rules, or test limits removed; 0 rows added or rewritten in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L92) (Check column only), and the rewritten sentence in [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L998) is 21 words.

5. gaps: `station_add_quote` omits the 1-track -> 2-track station base-price delta when `loops::on_loop` is false, and the planned test won't catch it.
- Readers table verified against `git grep` for `passing_candidate`, `passing_allowed`, `passing_quote`, `passing_ops`, `fits`, `upgradeCellState`, and `oneTrackAny`: all match.
- **Pricing gap:** [station_add_quote](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L464-L498) sums only `track_cost_span` and `pushes_price` delta. Previously it only ran on `>= 2`-track stations where [station_cost](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/cost.rs#L760-L765) doesn't change (`tracks == 1` is false before and after). On one-way single track (`1 -> 2` tracks), [priced_tracks](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L751-L753) keeps the 1-track price only while [on_loop](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L84-L140) is true. Whenever `on_loop` is false — e.g. a long station where `platform + 2 * 80 m > loop_cap(1, 25 m)` (464 m for rail, or shorter with outward-platform parting) or a station near a one-way leg's junction with double track where `single_beyond` ([loops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L101)) sees `tracks(c) >= 2` — [station_price_owed](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L778-L783) charges `station_base_price(2) - station_base_built(1)` at Construct (and adds it to the blueprint total), which `station_add_quote` does not include.
- **Test gap:** The planned `t7186` test places a 120 m station at the middle of a 2000 m leg (where `on_loop` is true) and only asserts `cash spent >= quote` (unlike [passing_tracks_price](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake/tests.rs#L271) which asserts `(bp1 - bp0 - quote).abs() < 1e-6`).
- **Fix:** Include the station base-price delta in `station_add_quote` when a 1-track station won't qualify as `on_loop` after widening (or compute it from the widened span length / end adjacency), and assert `(bp1 - bp0 - quote).abs() < 1e-6` in `t7186` for both a loop-length station and a non-loop (long or junction-adjacent) one-way single-track station. Also run `upgradeEligibility.test.ts` alongside `npm run check` since `upgradeRules.ts` is edited.

6. goals: none further away
T-7186 carries no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L650-L652). Across [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md), the plan removes a special-case refusal (no new refusal for T4/T9), adds 0 rules to `track-rules.md` (T8), and keeps existing track/stop/perf invariants intact.

CHECK: PASS WITH FIXES
