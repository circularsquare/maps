VERDICT: simplest
The crossover mark is already stored once in the sim ([tracks.rs:339](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tracks.rs#L339)) and already skipped by `segments_of` in T-7345 ([crossings.rs:153-163](file:///C:/Users/anita/projects/maps/.tw-trees/t7345/trainworld/sim/src/track/wasm/crossings.rs#L153-L163)). Exposing it beside `edge_infer` ([oneway.rs:31](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L31)) through the existing `edgeOwn` -> `ClockEdge` -> `TrackEdge` pipeline and filtering crossovers out in `TrackPicture` and `wayGround`'s `adj` avoids shape guessing (`isXo` at [trackSnap.ts:178-182](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L178-L182)) and avoids changing what box select holds for Remove/Copy/drag.

2. edit time ok
`edge_crossover` is O(1) and called in `edgeOwn` only for `tracks === 1` on scoped/deep edges ([stateRowsParts.ts:534-538](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L534-L538), [stateRows.ts:487,514,763](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L487)). `withoutCrossovers` uses `edgeOf` (binary search, [worldDiff.ts:148](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/worldDiff.ts#L148)) and omits `p.nodes` so `trimNodes`/`dragNodes` ([blueprintPick.ts:45-62](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L45-L62)) will not scan `w.edges` per render.

3. derived state: none
`ClockEdge.crossover` / `TrackEdge.crossover` is a direct copy of stored `Tracks::is_crossover()`, built in `edgeRow` and compared in `edgeSame` ([stateRowsParts.ts:526-551](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L526-L551)).

4. visible: as asked
Matches her 12-21 answer ([TASKS.md:712](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L712)): `+` appears on boxed track with a crossover and leaves the crossover alone; Shift+click past a crossover also enforces `pathTo`'s existing "never through a crossover" comment ([blueprintPick.ts:258-259](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L258-L259)). No new or changed strings.

4b. limits: ok
No fixed speed/memory numbers, no removed penalties/rules/test limits, and 0 track rule rows added or rewritten.

5. gaps: two small fixes
- In `.tw-trees/t7345`, `t7345_crossovers_left_alone` has no `#[test]` attribute ([addtrack_tests.rs:642-643](file:///C:/Users/anita/projects/maps/.tw-trees/t7345/trainworld/sim/src/track/wasm/addtrack_tests.rs#L642-L643)). If T-7345 lands that way, assertions added inside it will not run under `agent_cargo.py test`; ensure `#[test]` is on `t7345_crossovers_left_alone`.
- In `walkEdges` ([stateRows.ts:514](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L514)), `!deep ? r! : edgeOwn(a, id, tracks)` passes the cached `ClockEdge` (where `crossover` is optional/absent when false). Ensure `edgeSame` compares `Boolean(r.crossover) === Boolean(own.crossover)` so `undefined` vs `false` never triggers needless row rebuilds.
- All other readers in the plan's table (`is_crossover()`, `edgeOwn`/`edgeRow`/`edgeSame`, `pickStretch`/`pickPlace`/`onePlace`/`wayGround`), master-behaviour claims, fixture (`scenes::straight` + `draw_xo`), and done command match the code.

6. goals: none further away
No goal tag on [TASKS.md:711](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L711). No new refusal, rollback, undo, or track-rule row is added, and no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true.

CHECK: PASS WITH FIXES
