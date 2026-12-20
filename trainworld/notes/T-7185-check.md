VERDICT: simplest
Deleting `overtake::passing_at` ([overtake.rs:43-45](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake.rs#L43-L45)) and the `!passing_at` guard in `build_nodes` ([capacity.rs:682](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L682)) lets `overtake::plan` ([overtake.rs:139-283](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake.rs#L139-L283)) read the runs' own tracks via `capacity::stretches`' existing `Detour`s ([capacity.rs:1172-1177](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L1172-L1177)). Verified `set_passing` ([overtake/tests.rs:42-45](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake/tests.rs#L42-L45)) already applies `passing_batch` through `TrackWorld::apply` ([world/history.rs:85-91](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L85-L91)), so no test-helper groundwork is needed.

2. edit time ok
Removes per-stop and per-passing-train `passes_beside` walks (up to 4 nodes each way) from `overtake::plan` and `capacity::build_nodes` ([capacity.rs:682](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L682), [overtake.rs:158,247,269](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake.rs#L158)). No new scan, skipped cache, or per-edit save work.

3. derived state: none
`Run::segs` and `Detour` already exist; removing `passing_at` deletes a derived check rather than adding state.

4. visible: as asked
Locals only wait at passing stations where the express arrives on a different track, and non-stopping trains hold their own platform track for `PASSING_S` (40 s) as at every other station. No new UI or player text (the line-panel hint is parked in "Not asked for").

4b. limits: ok
No fixed speed or memory stop rule. The removed `passing_at` / free-track capacity clause ([capacity.rs:682](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L682), [docs/track-and-service.md:1357-1359](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1357-L1359)) names what it held up (the v0.4 assumption) and the tests affected (`passing_tracks_free_the_platform`, settle tests). Zero rows added or rewritten in [docs/track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md).

5. gaps: one missed reader of `plat` in `capacity::build_nodes`
- `passing_at`, `active_node_tracks`, `passes_beside`, `ResKind::Platform`, and doc/wiki references (`free track`) all match independent `git grep` results; [wiki/line-capacity.md:9](file:///C:/Users/anita/projects/maps/trainworld/wiki/line-capacity.md#L9) already states the `PASSING_S` rule without the old exception.
- Missed reader: `build_nodes` reads `plat` via `here` at [capacity.rs:725,733](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L725-L733) to add `CROSS_TURN_S` when another line uses a turning train's platform track. Once non-stopping trains at passing stations push to `plat`, a train turning on a platform track an express passes through will now get `CROSS_TURN_S` (physically consistent, worth adding to the readers table).
- Done command, `passing_tracks_free_the_platform` expected-result gate, and `t7185_no_overtake_on_one_track` fixture (`shinkansen`, `set_passing`, `side_places`/`platform_stop` as in [overtake/tests.rs:481-483](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake/tests.rs#L481-L483)) are all sound.

6. goals: none further away
[TASKS.md:637](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L637) carries no goal tag. No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true: no refusal or rollback is added, no `track-rules.md` row is added, and edit work decreases.

CHECK: PASS WITH FIXES
