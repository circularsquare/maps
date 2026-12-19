VERDICT: simplest
Renaming `single_step` to `track_step` ([ways.rs:443-449](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L443-L449)) and using it for every track count in `track_trace` ([ways.rs:271-311](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L271-L311)) deletes the 2+ branch and the `single` flag/guards; `crossover_through` ([ways.rs:405-426](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L405-L426)) already inspects piece ends only, and `joint_slot` ([net/conns.rs:1481-1504](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L1481-L1504)) pairs only `(cur, oe)` slots in `node_conns`. `track_on_past_crossover` ([net/conns.rs:1745-1754](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L1745-L1754)) stops at stations, so it cannot replace this walk.

2. edit time ok
`track_trace` runs only on explicit way edits, reach/effect previews, `agreed_way`, and double-click picks ([wasm/oneway.rs:83,89,223,230,398,441](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L83)); at a double's 3-end crossover node, `crossover_through` calls `crossover_across` three times, short-circuiting on `!in_run` for both double ends.

3. derived state: none
`track_step` and `track_trace` are pure reads; set ways stay stored once per track on `TrackRec::way` via `oneway_plan` ([wasm/oneway.rs:395-414](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L395-L414)).

4. visible: as asked
One track of a double keeps its set way (and double-click pick via `trace_track`, [blueprintPick.ts:115](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L115), matching T-7117) past a crossover out to forks/ends, while scissors (4-end nodes) still stop it and are noted under "Not asked for". No new player text; one changelog fix item.

4b. limits: ok
No fixed speed/memory numbers, no removed penalties/rules/test limits, and 0 track rule rows added or reworded (only R12's Check column in [track-rules.md:69](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L69) gains the new test).

5. gaps: none
Independent grep confirms every reader of `single_step` ([ways.rs:290,465](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L290)) and `track_trace` ([ways.rs:320](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L320), [wasm/oneway.rs:230,441](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L230), [oneway_tests.rs:190,239](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway_tests.rs#L190), [tracksel_tests.rs:46](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tracksel_tests.rs#L46), plus app/fuzz callers) matches the plan's table. The done command matches the sim budget, `t6069` ([oneway_tests.rs:183-226](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway_tests.rs#L183-L226)) is covered by the stop rule, no off-by-default setting is added, and `set_tracks_way` is free ([wasm/oneway.rs:384](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L384)).

6. goals: none further away
[TASKS.md:987-989](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L987-L989) carries no goal head tag. No refusal, rollback, or extra rule is added (Track 4, 6, 8, 9 and all other goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) are unaffected or unchanged).

CHECK: PASS
