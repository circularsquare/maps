VERDICT: simplest
The invariant (by-axis platforms only where no track reaches the node; every on-track station stored as an anchor or home piece) removes derived by-axis lookups by closing the two load-conversion gaps (`home_pick` on 3+ ports, per-line rollback in `merge_old_stations`) without moving platforms at termini or junctions (Track 1).

2. edit time ok
`merge_old_stations` runs only on load of pre-level-48 saves ([load.rs:139](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L139)). Allowing `ports.n > 2` in `home_pick` ([stations.rs:409](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L409)) adds no per-edit scan (`home_ops` already visits touched nodes at [reroute.rs:192](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L192)).

3. derived state: none
No derived state is added; derived by-axis readers (`axis_platform_slots`, `axis_slot`'s `axis_swap` fallback, `stop_point_as`'s `beside`, `node_place`) are deleted.

4. visible: as asked
Only pre-2026-11-29 saves are affected on load (more stations merge into anchors instead of whole-save rollback; 3+ port junction stations home onto a piece; same places and lines). No new UI, text, or changelog item.

4b. limits: ok
No fixed speed/memory numbers in stop rules, no penalties/rules/test limits removed, and 0 track rule rows added or rewritten.

5. gaps: keep `rail_lines_at`'s `None` arm (`passing.rs:370`); clean up or note dead `axis_heading` in `platpic.rs`
- **Missed reader / broken delete:** the plan deletes `rail_lines_at`'s `None` arm ([passing.rs:370](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L370)) claiming only `passing_ops` reads it, and omits `rail_lines_at` from its Readers list. `outer_plat_ops` calls `rail_lines_at` at [passing.rs:166](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L166), and `construct_batch` ([links.rs:211](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L211)) passes 2-port home-piece node stations (`station_passing_state == 1`, [compile.rs:1214-1221](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1214-L1221)) into `Op::Outer`. Deleting line 370 breaks `outer_plat_ops` for home-piece node stations — keep it.
- **Minor missed reader / dead code:** `station_joint_pieces` is also called at [passing.rs:64](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L64) (already inside the deleted `legacy_windows` arm). In [platpic.rs:429-440](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic.rs#L429-L440) and [platpic.rs:485-491](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic.rs#L485-L491), `axis_heading` and the non-`by_track` `station_rows` branches become unreachable once `station_place` reads `slot_place` only, and can also be deleted.
- **Edge case to watch:** at an unequal-count 3+ port junction, `home_mate` ([conns.rs:1500-1521](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L1500-L1521)) returns `None` for a branch on the same side as the home piece; the plan's `held-saves.mjs` stop rule covers any real-save breakage. Done command, test setups, and fixture are otherwise complete.

6. goals: none further away
T-7287 has no `{goal:...}` head tag ([TASKS.md:865](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L865)). No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made further away: no new refusal or rollback a player can meet (`merge_old_stations` reduces rollbacks on old saves; `legacy_windows`/`station_reach` already refuse home-piece stations).

CHECK: PASS WITH FIXES
