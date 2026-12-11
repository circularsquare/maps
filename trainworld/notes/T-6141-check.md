VERDICT: simplest
Collapsing the two per-direction move scans in [compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1166-L1171) into one check (`!nt.moves.iter().any(|m| m.0 as usize == k || m.1 as usize == k)`) unifies one-way and two-way ends with no branch on track way and no stub-turn lookup. One owner ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1154)), no new state, and no overlap with T-6017.

2. edit time ok
`node_unusable` runs only on read in [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L781), [flip.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/flip.rs#L28-L44), and the `ways = false` refusal fallback in [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1331). The change does at most one pass over `nt.moves` per checked end instead of up to two; no new scan or per-edit/per-preview work.

3. derived state: none
`node_unusable` continues to compute its bits on demand from `node_compiled(n)` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1159)).

4. visible: as asked
Clears the false red "Unusable diverging/converging one-way track" badges at crossovers, scissors, and two-way tracks inside doubles (135 of 140 on her Tallinn save), leaving the 5 real unfed one-way lanes, and stops `flip_right_hand` ([flip.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/flip.rs#L28-L46)) from falsely listing two-way track as unusable after a side switch. No new UI or player text.

4b. limits: ok
No fixed speed or memory stop rules (no benchmarks); stop rules check the structural counts and end ways on her save and in `stubturn_tests.rs`. No penalty, rule, or test limit is removed; existing tests in [lanes_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lanes_tests.rs#L586-L669) and [lane_preview_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lane_preview_tests.rs#L560-L609) remain unchanged.

5. gaps: none
Independent `git grep` confirms every caller of `node_unusable`, `ends_paired`, and `UNUSABLE_*` matches the plan's readers table. In [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1299-L1308), `track_steps` already walks `nt.moves` undirected, so dropping two-way ends from `node_unusable` cannot change `OneWayReach` vs `LinePath` refusals. Fixtures (`arrival_pair` and `t5415_stub_turn_facing_manual` in [stubturn_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stubturn_tests.rs#L84-L145); `load_real` in [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L369)), done commands, and docs ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L83), [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L480), [test-scenes.md](file:///C:/Users/anita/projects/maps/trainworld/docs/test-scenes.md#L50)) all match (minor pre-existing note: [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1177-L1179) also still has the pre-T-6081 "One-way single track" phrasing). No edit pricing affected.

CHECK: PASS
