VERDICT: simplest
One walk (`side_meet` returning `SideMeet { Joins, Ends, Parts }`) in [compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L891-L980) serves both `passes_beside_track` (overtakes/capacity, unchanged) and `passing_pair_track` (`station_passing_state`). Storing a flag on stations would require repair on every track delete, split, join, undo, and old-save load.

2. edit time ok
`side_meet` runs the same `PASS_REACH` (4-node) walk and `track_moves` calls as the current `meet` closure in [compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L903-L919). At Construct ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L219-L232)), an end station with planned passing tracks now enters `pass_st`, where `outer_plat_ops` ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L337)) stays on `passes_beside_track` and is a cheap no-op.

3. derived state: none
`station_passing_state` continues to read the compiled track graph directly, with no new stored state to sync.

4. visible: a quad end station already fed by a double (and a mid-line station on a short quad stub dead-ending within 4 nodes on one side and merging on the other) also shows passing tracks as on, consistent with how quad through stations fed by doubles already behave.
Matches [StationUpgrades.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationUpgrades.tsx#L80-L90) and [upgradeRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/upgradeRules.ts#L122-L125); no new player text, no capacity or overtake changes.

4b. limits: ok
No fixed speed or memory thresholds, and no penalties, rules, or test limits removed.

5. gaps: none
- **Readers:** `git grep` confirms every reader of `station_passing_state` ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L41), [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L219-L220), [upgrades.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/upgrades.rs#L142-L143), [clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L33-L38), [upgradeRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/upgradeRules.ts#L14), and tests) and `passes_beside` / `passes_beside_track` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L883-L968), [passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L337), [overtake.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake.rs#L44), [capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L570-L583), [overtake/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake/tests.rs#L802)) matches the plan's table.
- **Pricing / charging:** no new post-edit step; `passing_quote` ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L177-L184)) and `passing_ops` both gate on `passing_windows` (`ps > 0 && node_tracks > 2`), and [upgradeRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/upgradeRules.ts#L24-L52) already zeroes price when `passingState > 0`.
- **Fixture & done command:** [reach_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/reach_tests.rs#L4-L37) (`terminus_track(3000.0)`) is a clean fit; minor note: it starts unbuilt, so calling `construct_all()` before `add_passing_tracks` in a second sub-case would also exercise the `edge_built` `has_planned_pass` branch ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L959-L970)). Done commands (`agent_cargo.py test`, `gates.mjs --change fix`) match `CLAUDE.md`.

CHECK: PASS
