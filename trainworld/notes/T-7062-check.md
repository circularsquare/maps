VERDICT: simplest
Deleting the legacy node/split station builder in [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L453-L487) and [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L797-L836) leaves one station-placement path (`station_on_edge` -> `station_ops_with`) storing `StationData::at` once at placement instead of deriving platforms from `one` via `home_at`. Keeping `add_station(1, n)` as the pointer-less wrapper preserves [clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L246) and [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1105).

2. edit time ok
The pointer-less kind-1 path now enters `station_on_edge` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L490-L511)), using the existing `resolve_edge_pick` / `end_slide` walk with no new whole-world scan, cache skip, or save-wide work.

3. derived state: none
Removes the remaining builders that created empty-`at` stations relying on `home_at`; no derived state is added.

4. visible: as asked
No player-facing strings, controls, or rules change; the rare pointer-less node click ([clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L246), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1105)) now places the same end anchor as a normal click.

4b. limits: ok
No fixed speed or memory numbers; no penalty, rule, or test limit removed; 0 rows added or rewritten in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md) (`R33` at line 154 and `E14` at line 89 stay valid).

5. gaps: none
Independent `git grep` confirms all 55 Rust files (122 calls) in [T-7062-callers.txt](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7062-callers.txt), all 4 standing checks (17 lines), and every reader of `station_at`, `station_ops`, `station_ops_with`, `one_for_node`, `one_at`, `lane_one_at`, `old_pick`, `Build::node_station`, `node_station()`, `chain`/`chain_with_tracks`, and `set_old_station` match the plan's readers table (0 `preview_station(1/4)` callers outside `app/`).
Minor notes for the worker briefs (non-blocking):
- In L4's checks, the returned anchor id from `api.last_stations()` is also passed to `set_station_upgrade`, `link_stations`, and `construct` (not only `set_line_with_trains`), e.g. [t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L403), [t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L655), [t2290-line8-game.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2290-line8-game.mjs#L70), [t2405-express-game.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2405-express-game.mjs#L75).
- In L1, renaming `node_station()` to `joint_station()` means [pick_removal_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/pick_removal_tests.rs#L40-L53), [polylines_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines_tests.rs#L694-L702), and [platform_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/platform_tests.rs#L176-L185) will test an anchor spanning a joint rather than a ported old-save node station; update their comments if misleading.
- In T-7062, also drop the stale `u32::MAX`/`anchor` lines in `station_ops`'s doc comment ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L677-L682)) and the `one_at` doc mention in [platpic.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic.rs#L421).

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L845-L847) carries no `{goal:...}` tag on T-7062. No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) moves further away: Track 1 and Track 2 are slightly better (deletes the legacy `unjoin_near_after` in `station_ops_with`), and Track 9 gets no new refusal.

**Split judgement:**
- **Order holds:** L1 lands first (adds `tool_station` and updates `scenes.rs` + scene users); L2, L3, and L4 have zero file overlap with each other and run in parallel `{after L1}`; T-7062 deletes the builder `{after L2, L3, L4}` once no non-app callers remain. Every landing leaves the full suite passing.
- **One worker run per landing:** L2 (13 files, 36 calls), L3 (23 files, 33 calls), L4 (14 files, 36 calls), and T-7062 (3 files, delete) are cleanly one Neon run each. L1 is the heaviest (24 files: `util.rs`, `scenes.rs`, 9 `wasm/tests/` files with 34 calls, 4 `node_station()` files, 9 `chain` files, `docs/test-scenes.md`), though the 16 scene-user edits are mostly 1-line renames/destructuring, so it still fits one ~90 min run.

CHECK: PASS
