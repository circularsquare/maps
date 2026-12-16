VERDICT: simplest
Deleting the direction-change join/pair repair (`set_way` call in [oneway.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L455), `way_op` at [oneway.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L465-L469), `way_conns`' Bundles loop at [oneway.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L316-L359), and the 4 non-laying `way_conns` callers) leaves joins stored once at laying with no repair step. Lay-time direction-picker singles ([draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L550-L569)) and double-to-single cuts ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L1292)) are explicitly left out of scope.

2. edit time ok
Removes `way_conns` (`node_ends` + `connector`) and `set_way` join loops from [oneway.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L455-L468), [crossings.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L143), [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L221), [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L1400), [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1394), and [rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L1201). Adds no scans, skips no caches, and adds no whole-save work.

3. derived state: none
No new state is added; the repair pass that re-derived joins/pairs after way changes is deleted. Usability badges remain derived on compile via `node_unusable` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1262)).

4. visible: as asked
Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L800-L803): reversing or setting a track's direction changes only its direction; joins and drawn ends stay put, R58 shows the existing unusable badge where the joined track can't feed it, and existing confirm dialogs (`oneway_effects_many` / `track_way_effects`) name affected lines. No new UI or text.

4b. limits: ok
No stop rule uses a fixed speed or memory number. R12 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L94) is tightened rather than relaxed, and the 3 test expectation updates ([lanes_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lanes_tests.rs#L444), [conns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/conns_tests.rs#L1019), [trackflip_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/trackflip_tests.rs#L1017)) and 1 fixture edit ([vias_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias_tests.rs#L228)) name exactly what they previously asserted.

5. gaps: none
- **Readers:** `git grep` across `trainworld/sim/src/track/` and `trainworld/app/src/` matches the plan's readers list for `way_conns`, `way_op`, free fn `set_way`, and `oneway_plan`. Minor cleanup note for Step 2 (caught by compiler): removing `way_conns` makes `held` ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L205)), `reduced_edges` ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L1279)), and `reduced` ([rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L1195)) unused, so drop those bindings too.
- **Done command, tests, fixture:** Targeted tests plus `--full` and `gates.mjs --change fix` fit the "Trip figures, sim" budget with no app/load changes; `single_bypass_line`'s 4 callers in [vias_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias_tests.rs#L324) do not require `a - ja` or `jb - b` to be double track; `t6111` and `t6146` in [trackflip_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/trackflip_tests.rs#L277-L360) already assert no extra pairs on reversal.
- **New off-by-default mode / post-edit pricing:** Neither applies (no new setting; edits remain free and remove a step).

6. goal T6 still untrue: station template/tracks at joints, exact platforms on stop-list edits, waypoints, bus stops, outer-track platform sides, narrowed selections, and lay-time one-way single auto-move still override picks; held by T-6485, T-6486, T-6488, T-6490 (and nobody yet for survey rows 7/9 and lay-time `draw.rs` `finish_single_way`).
goals: none further away
All goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) are unchanged or improved (T1, T3, T6 closer; R12 adds no rule or exception for T8).

CHECK: PASS
