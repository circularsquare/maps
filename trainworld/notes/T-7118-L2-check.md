VERDICT: simplest
Landing 1 already put R9 under one read-only owner, `Network::meet_pairs_skip` ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L623-L704)), feeding `lay_joins`, `pair_met_ends`, I6, and `unjoined_meets`. Changing its pairing condition from "both ends unpaired" to "either end unpaired" (seeding `used` from `stored` and skipping `used[i] && used[j]`) fixes both live edits and saved merges in one place without patching individual producers.

2. edit time ok
`lay_joins` ([reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L88-L106)) still passes only the touched nodes to `meet_pairs_skip`, which runs pairwise over at most 32 ends per node and calls `off_track_in` only for candidates with at least one unpaired end within `LEAD_M`. No whole-world scan on edits/previews, no loop over stops or lines, and no cache skipped; `pair_met_ends` ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L707-L732)) runs once on load for saves below `MET_PAIRS_LEVEL` (102).

3. derived state: none
Added pairs are stored in `node_conns` via `Op::Conns` / `set_conns` and `Join::Auto` on `edge_recs`; no new derived state is introduced.

4. visible: as asked
Matches Anita's instruction ("attach any loose ends that match up exactly") and approved R9. Drawn merges where outer tracks meet a narrower rail within `LEAD_M` are joined so lines route through them; tracks ending a track away stay untouched, and old-save outer-join bending remains out of the build.

4b. limits: ok
No fixed speed or memory stop rules; no penalty, rule, or test limit removed; 0 track rule rows added, removed, or rewritten in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L65) (only R9's Check column gains the new test).

5. gaps: none
- Readers verified by grep: every caller of `meet_pairs` / `meet_pairs_skip` ([reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L102), [conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L619), [conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L711), [invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L537), [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L184), [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L1422)), `pair_met_ends` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L264), return value unused), and `MET_PAIRS_LEVEL` ([save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L472-L473), [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L263), [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L1443), [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1211)) matches the plan. `save-levels/BASE` (59) + 42 existing `.level` files = 101, so `T-7118-2.level` brings `LEVEL` to 102.
- Done command (`agent_cargo.py test --full`, `agent_cargo.py wasm`, `gates.mjs --change fix`, plus `held-saves.mjs` and NYC figure diff at landing) matches the sim budget row; fixture (`t7118_a_merge_that_meets_is_joined`) verifies its 4-pair merge premise and fails on master first; no new mode/option starts off; no edit pricing step is affected.
- Minor implementation notes (non-blocking): in [conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L695-L699), checking `at[idx].loose` before `at = trial_at` avoids pushing a loose end twice to `clear_loose` if it pairs twice; in [held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L193), calling `unjoinedMeets(api)` only when `old` is truthy keeps `pin` working on older archived WASM while still failing `check` on stale builds.

6. goals: none further away
`T-7118` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L932-L934)) has no `{goal:...}` head tag. No refusal, rollback, or rail move is added, so no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) moves further away, and Track 3 gets truer.

CHECK: PASS
