1.
VERDICT: simplest
- Reusing the existing `self.crossings` loop and `PlatformIndex` in [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L147-L177) with one shared ±1 m span helper shared with `check_anchor` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1186-L1191)) and `check_station` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1123-L1128)) is the simplest model: one predicate, one issue (`Issue::PlatformCrossing`), no new state.

2. edit time ok
- No new world scan: it piggybacks on `validate`'s existing `self.crossings` pass ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L147-L151)), does zero extra work when an edit makes no flat crossing with an unedited piece, and otherwise adds only the crossed unedited pieces to the bounded `anchors_near` (`NEAR_REACH_M` = 400 m, [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1683), not 300 m as the plan writes) + `platform_index` lookup.
- Whole-network callers (`realsave.rs:586`, `bench.rs:248`) pass all edges, so neither side is unedited and the new check is skipped.

3. derived state: none
- `PlatformIndex` is built locally inside `validate` and dropped on return; nothing is stored or cached across edits.

4. visible: as asked
- Refuses drawing, moving, or reshaping track across a platform at grade with the existing `issues.platformCrossing` text ([issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L15-L46), which selects tram vs. rail wording via `onTram()`), while preserving older saves' existing crossings.

4b. limits: ok
- No fixed speed or memory stop rules; removes no penalty, rule, or test limit.

5. gaps: ported node stations missed; keep crossed pieces out of `scope_set`; minor readers-table omission
- **Ported node stations are NOT in `PlatformIndex`:** the plan's claim that "since T-5861 every station on track is an anchor in the platform index" ([T-6945-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6945-plan.md#L20-L21)) is false. `anchor_of` returns `None` whenever `port_count(n) != 0` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L482-L488)), `anchors_near` only collects `stops_cut_on` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1526), [derived.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L305)), and stations placed on a joint still stay on the node with `Where::End` ([wasm/stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L759), checked by `check_station` at [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1086-L1129)). Fix: in `validate`'s flat-crossing check for `(other, s)`, also check `edge_a[other]` (span `0..reach`) and `edge_b[other]` (span `len - reach..len`) when `platform_len(n) > 0 && (1..=2).contains(&port_count(n))`, using `platform_reach(n)` and the same ±1 m helper.
- **Keep crossed unedited pieces out of `scope_set`:** pass `scope` + crossed pieces to `anchors_near`, but build `scope_set` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L171)) from `scope` only, so `check_node_with` does not re-run on stations on crossed unedited pieces and flag their pre-existing crossings.
- **Readers, tests, done command:** `Issue::PlatformCrossing` and `PlatformIndex::on_piece` readers match grep; `validate` has 4 unlisted test callers (`bridge_tests.rs:54`, `rebuild_tests.rs:176,492`, `station_sweep_tests.rs:17`, `water_gap_tests.rs:35`), all passing all live edges and unaffected. Rollback forgiveness works for both `apply_checked_core` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1268-L1269)) and `sketch` via `recheck_issues` -> `validate_only` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L423-L449)). Fixture (`spread_tests.rs`) and done command (`agent_cargo.py test` + `gates.mjs --change fix`) are sound; no new setting or post-edit pricing step.

6. goal T4 still untrue: closes T4's "intersects with a platform" bullet, but T4's "refused only in these cases" is still held by T-6492 and T-6497 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L907-L911)); goals: none further away
- T4 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L8-L13)) explicitly lists "it intersects with a platform" as a refusal case, so this refusal serves T4 rather than moving it further away. R10 is edited in place (0 rows added, no "except"/"unless"), so T8 is unaffected.

CHECK: PASS WITH FIXES
