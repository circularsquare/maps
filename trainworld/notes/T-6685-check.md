VERDICT: simplest
Rewrites the hand-built chain/quad/crossing test helpers to use the player's `TrackApi` edit calls (`add_route`, `set_tracks_way`, `set_parts_tracks`, `add_track`, `add_line_via`, `add_station_as`), folds the duplicated chain scenes onto one `scenes::chain`, and settles answered test edits in `run_answered` under `#[cfg(test)]` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L157-L177), [scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L12-L81)). Keeping the bare `TrackWorld` kit in [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tests.rs#L79-L96) avoids curving corners and changing expected round trips.

2. edit time ok
L1–L3 touch only test files, [test-scenes.md](file:///C:/Users/anita/projects/maps/trainworld/docs/test-scenes.md), and [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs). L4's `settle_each` runs `settle_owed()` in [edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L157-L177) only in `#[cfg(test)]` builds; no production path changes.

3. derived state: none
No production or derived state is added; `settle_each` is a test-only flag on `TrackApi` ([wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L382-L384), [wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L752-L757)).

4. visible: as asked
Test helpers, a test-only switch, docs, and a source gate only; no player-visible change.

4b. limits: ok
No fixed speed or memory stop rules, and no rule, penalty, or test limit is removed (no test deleted, no `#[ignore]` added, no assert edited, and planted faults F1–F5 verify coverage before and after).

5. gaps: two small setup details in L1/L2 (readers table, done commands, fixtures, and L4's opt-out list all match `git grep`; L4's `settle_each` starts on, not off, and no production pricing changes):
- `chain(api, bypass)` bow direction: L1 says the bypass is bowed 400 m north and L2 folds `trackflip_tests.rs#scene` onto `chain(.., true)`, but [trackflip_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/trackflip_tests.rs#L185-L186) bows by `if right_hand { 400.0 } else { -400.0 }` (unlike [addtrack_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/addtrack_tests.rs#L82) and [connect_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/connect_tests.rs#L416), which always bow `+400.0`). `chain` should take `bypass_y: Option<f64>` (or mirror by `right_hand` if `addtrack_tests`/`connect_tests` don't depend on `+400.0` for left-hand).
- `trackplat_tests.rs` `jump` case: L1 turns `east_pair` into `add_line_via`, but [trackplat_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/trackplat_tests.rs#L139-L142) calls `east_pair(&a, like, ps, 2, 1)` to get `(Vec<PathEntry>, Vec<PathEntry>)` for the deliberately refused `jump` path; rewrite that call to read `line_path(stop)` / `back_path(stop)` from the `stop` line created at [trackplat_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/trackplat_tests.rs#L132).

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1070) has no `{goal:...}` tag on `T-6685`. Because no production track, rendering, performance, or demand code changes, no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is moved further away.

CHECK: PASS WITH FIXES
