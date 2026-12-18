1.
VERDICT: simplest
`Issue::NoRoomForCrossovers { line, from, to }` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L993-L994)) and `noRoomForCrossovers` ([issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L135-L143)) already encode turnback (`from == to`) vs. between (`from != to`) vs. plain fallback (`to == u32::MAX`). Fixing `lay_candidate` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L275-L330)) to uphold that encoding avoids any new flag or app change.

2. edit time risk: `stops_beside` as planned calls `anchors_by_record` inside a cycle walk
[T-6933-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6933-plan.md#L29-L31) has `stops_beside` check `anchors_by_record`, which scans all `self.platforms` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L609-L624)) on every step of the cycle walk (hit on dry-click hovers too). Fix: drop `anchors_by_record` and use `net.path_nodes(all[k])` only—every anchor station already cuts its piece in `dedges.cuts` ([derived.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L269-L288)), so `path_nodes` ([store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L1044-L1051) -> `part_nodes` [derived.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L312-L320)) already returns both piece-end and anchored stations in O(1). With that fix, edit time is ok.

3. derived state: none
Station IDs are read from `cy.cycle` only when a candidate is refused.

4. visible: as asked
Through-stop and partway-reversal refusals name the two stations either side (`issues.noRoomForCrossoversBetween`), one-station loops fall back to `issues.noRoomForCrossover`, and real turnbacks stay `issues.noRoomForTurnback`; all three strings already exist in `en.json`.

4b. limits: ok
No fixed speed/memory numbers in stop rules; no penalty, rule, or test limit removed.

5. gaps: three fixes before/during build (readers verified by grep; done command, tests, and pricing ok)
- **T-6932 helper mismatch:** [T-6932-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6932-plan.md#L20) plans for `short_room` to call `stops_beside` directly at `crossing_at`. If the short candidate in T-6932 is a real run-end turnback at a platform (dropped by `build_cands`'s `tight <= room` gate), calling `stops_beside` alone would return `(prev, end)` instead of `(end, end)`, breaking T-6933's invariant. Expose one helper in [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs) (e.g. `no_room_stops(net, &cy.cycle, &all, i)`) that owns the single rule (`path_dir(p) != path_dir(q)` at a run end with `platform_len(station) > 0` -> `(station, station)`, else `stops_beside`) so both `lay_candidate` and T-6932's `short_room` share it.
- **`stops_beside` walk & `anchors_by_record`:** Drop `anchors_by_record` (see item 2). Walk backward from `k = i` checking `net.path_nodes(all[k]).0` (at or behind the start of `all[i]`'s part) and forward from `k = i` checking `net.path_nodes(all[k]).1` (at or ahead of its end); checking `.1` backward from `i - 1` would still return `all[i]`'s exit station whenever `all[i - 1]` lies on the same part.
- **Minor notes (no code risk):** Readers grep also found [clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L493) (presence check only, unaffected) and `refusalText` callers at [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L244), [lineActions.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineActions.ts#L251), and [world.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L233) (unaffected). In the fixture, `scenes::straight(3, ...)` ([scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L497-L503)) places platforms on all 3 tracks, so add the 2-track middle station via `add_station_as` (as in [reach_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/reach_tests.rs#L248)).

6. goals: none further away
T-6933 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L948). It adds no new refusal and changes only the station pair on an existing `NoRoomForCrossovers` refusal; no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) moves further away.

CHECK: PASS WITH FIXES
