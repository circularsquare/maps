VERDICT: simplest
Decode cannot home directly because `home_pick` needs node ports and headings from the first derive ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L424-L448)), and `convert_frame` cannot convert in place because [demand_mem.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/demand_mem.rs#L367) loads the output at the original save level. Storing decoded bundle-0 slots in `LoadTable` and running one `home_saved` step after the first derive (folding in `turn_old_axes`/`Turned` and removing `home_stations`/`carry_stations`) is the simplest model.

2. edit time ok
Edits are unchanged (`home_ops` passes `&[], false` to `TrackRemap::home`, [remap.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/remap.rs#L396-L407)). Load does one node pass, one line/table pass indexed by node, and one derive (one derive fewer than master's `turn_old_axes` + `home_stations`, [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L37-L85)); paste adds one clip-sized derive ([copy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/copy.rs#L161-L171)).

3. derived state: none
`load_table.stations` is decode output only, taken once by `home_saved` on load/paste (or written back by `convert_frame` before load) and never maintained across edits.

4. visible: as asked
No change in normal play; the one old-save change (level-47-or-older by-track stations on straight joints merging while keeping their tracks) is already decided by the orchestrator at the top of the plan.

4b. limits: ok
No fixed speed or memory numbers in stop rules. The only rule change is `station_merge_within` replacing `net.by_track(n)` with `net.home_end(n).is_none()` ([legacy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/legacy.rs#L313)), which the plan names and justifies (section 2.3).

5. gaps: four small fixes before or during build
- **Fixture in tests 2 & 3:** `standin_plat_scene()` places `s_east` and `stand_in` as anchors (`anchor_of` is `Some`, `home_end` is `None`, [save/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/tests.rs#L1005-L1008)), so `tests::unhome(w, m, true)` will panic on `assert!(w.net.home_end(n).is_some())` ([tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tests.rs#L84)). Use a node-station fixture with a platform pick (e.g., `scenes::node_station()` with a pick on `s.mid`, or `t5600_pinned()`).
- **Done grep vs. doc comments:** `git grep -n -e turn_old_axes ... trainworld/sim/src` matches comments in [net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L555), [net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1471), [save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L329), and [save/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/tests.rs#L2007); update those comments when removing `turn_old_axes`.
- **`LPX1` `unknown` guard:** In [decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L771-L780), `if !extra.is_empty()` will falsely increment `unknown` and skip setting `d.one = 0` when an `LPX1` entry contains only bundle-0 slots (which go to `load_table.stations` instead of `extra`); track bundle-0 additions too.
- **`same_as_anchor` platform order on flipped joins:** Dropping `merge_ops`'s re-lay ([legacy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/legacy.rs#L444-L447)) preserves carried platform order (`[key 1, key 0]` when a homed station's piece flips, as `m2` does in `t3961_chain_of_stations_with_flipped_pieces`, [legacy_merge_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/legacy_merge_tests.rs#L150)), which will trip `same_as_anchor`'s ordered `assert_eq!` at [legacy_merge_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/legacy_merge_tests.rs#L37). (The plan's stop-and-report rule catches this; no edit pricing/charging paths are affected, and all other readers in section 4 match master.)

CHECK: PASS WITH FIXES
