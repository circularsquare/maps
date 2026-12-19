1.
VERDICT: simplest
Folding the four inline `r.way != 0` / `default_way` copies ([tracks.rs:228](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tracks.rs#L228), [tracks.rs:238](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tracks.rs#L238), [compile.rs:346](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L346), [conns.rs:1598](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L1598)) into `Tracks::way`, splitting `Network::laid_way` out of `Network::slot_way`, and reading `laid_way` in `platform_one_way` ([stations.rs:216](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L216)) removes the fallback without changing saved two-way middle platforms.

2. edit time ok
`Tracks::way` is O(1); `platform_one_way` drops the `t.holds(slot)` -> `any_planned()` scan ([tracks.rs:390-392](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tracks.rs#L390-L392)); `Tracks::new` allocates two small `Vec`s (`n <= 16`) only at piece creation.

3. derived state: none
No new fields or cached state; `Tracks::way` and `Network::laid_way` are pure readers and `station_one` stays derived on read.

4. visible: as asked
Only a single platform on a held blueprint track on a 5+ bundle (or a held track with its own way) keeps its laid direction until Construct; the two-way middle track keeps today's direction and goes to Anita as a separate ask; no new strings or changelog item.

4b. limits: ok
No fixed speed or memory numbers; no penalty, rule, or test limit removed; 0 track-rule rows added or rewritten (R17 at [track-rules.md:84](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L84) only gains the new test name in its tests column).

5. gaps:
- **Test fixture does not produce any held slots** ([T-7054-design.md:98-105](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7054-design.md#L98-L105)): `add_track` never sets `held: true` ([addtrack.rs:88](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L88), [tracks.rs:520-531](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tracks.rs#L520-L531)); `t4520_built_single_keeps_running_until_construct` actually asserts `!t.holds(old)` before saving ([addtrack_tests.rs:246](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/addtrack_tests.rs#L246)). Widening a built 4-track piece to 6 with `add_track` leaves every slot unheld, so `slot_way == laid_way` already on master and the test would pass without the fix. `held: true` is only set in production by `loop_tracks` ([loops.rs:352](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L352), blueprint passing loop on a built single, then preserved across `add_track` via `widening_recs`) or in tests by `legacy_held_single` ([util.rs:13-19](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/util.rs#L13-L19)). Fix: build the held slot from a blueprint passing loop widened with `add_track` (or `legacy_held_single` + widen) and assert `edge_recs[e].holds(slot)` before placing the platform. Also use `set_tracks_way` (not `set_route_ways`, which only configures the next `add_route`) when setting an existing piece's slot way.
- **Loaded-save claim is wrong** ([T-7054-design.md:68,115-116](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7054-design.md#L68)): `held` flags *do* survive save/load — [encode.rs:332,343](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/encode.rs#L332) writes `holds(s)` and [decode.rs:542-550](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L542-L550) restores `t.held = h` whenever a planned track sits beside it (`t4520` only saw `!holds` after load because `!holds` was already true before save). Fix: correct the "What the player will see" and "Done command" rationale (a saved blueprint piece with a held slot on 5+ tracks or own way would now read its laid way on load; run `held-saves.mjs` or confirm no held save has such a piece).
- **Minor readers omission**: `Tracks::new` also has production callers at [tracks.rs:179](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tracks.rs#L179), [wasm.rs:671](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L671), [crossings.rs:835](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L835), and [draw.rs:635,760](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L635) (unchanged partners, so no behaviour risk). All `slot_way`, `default_way`, `platform_one_way`/`station_one`, and `defaultWayFor` callers match the plan.

6. goals: none further away
No goal tag on T-7054 ([TASKS.md:1025](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1025)). No new refusals, rollbacks, rules, or regressions against any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md).

CHECK: PASS WITH FIXES
