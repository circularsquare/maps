VERDICT: simplest
Extracting `TrackWorld::loop_ops` from `with_loops` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L903-L953)) and calling it once for the save in `lay_old_loops` ([loops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L504-L567)) removes the half-laid loop state by construction, shares one builder between placement and load, and deletes `laid_parts` and `pub(crate)` on `loop_edges`. No simpler model avoids half-laid node stations without breaking R13 or `loop_tracks`.

2.
edit time ok
`lay_old_loops` runs on load only ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L122)) and replaces one `apply_rerouted` per piece with one edit for the save; `with_loops` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L822), [onetrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/onetrack.rs#L141)) runs the exact same ops through `loop_ops`. No new scans, no per-edit/preview work, no cache skipped.

3.
derived state: none
Loop tracks, end ids, and `Op::Conns` pairs are stored once in the edit that lays them ([loops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L356-L435)).

4.
visible: as asked
Matches `T-6617`'s goal in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L760-L763): old saves get back their drawn passing loops at all 14 Polska stations with valid joins and running lines; no new UI or player text.

4b.
limits: ok
Step 1's stop rule and the default-suite reproduction stop rule use no fixed speed or memory numbers, and no penalty, track rule, or test limit is removed.

5.
gaps: two batching details in `lay_old_loops` need fixing before launch:
- **One un-splittable plan (e.g. a cut on a ramp) poisons the whole batch:** `loop_ops` sketches all plans' `splits` in one `Op::Batch` (as [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L918) does), returning empty ops if any single split fails with `Issue::SplitPoint` ([paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L559-L572), allowed for drawn loops per [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L858-L860)). Step 5 does not say what "One try" returns when `loop_ops` returns empty ops or `apply_rerouted` returns `Err`: treating empty ops as `Ok` silently drops every other loop on the save, while treating it as "all plans are suspects" falls back to per-piece laying and reintroduces the half-laid-loop bug on every other node station in that save. Fix: filter out plans whose splits fail before batching (as `passing_batch` skips refused stations at [passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L310-L321)) and treat `apply_rerouted` `Err` as all-suspects (as [passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L269)).
- **Eager `store_joins_ops` on outer split pieces while `conns_old == true`:** on master, `lay_old_loops` applies `splits` without `Op::Laid` ([loops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L520)) and `edges` with `Op::Laid` ([loops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L531)) in two calls, so [reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L101-L108) only stores joins at the loop pieces' ends. Combining `splits` + `edges` + `Op::Laid` in one `apply_rerouted` puts the outer remaining single-track pieces in `der.edges`, so `store_joins_ops` will also store joins at their far ends during `conns_old == true` before T-6604's cycle mend and `relay_load_lines`. Flag this for the worker to watch in `held-saves.mjs` (the `loop_ops` batch already runs `loop_link_ops` on all loop end nodes).
- Readers table verified against `git grep` (`with_loops`, `loop_edges`, `loop_link_ops`, `loop_splits`, `lay_old_loops` all match). Done command (`agent_cargo.py test`, ignored Polska test, `agent_cargo.py wasm`, `held-saves.mjs`, `gates.mjs --change fix`) and fixtures are complete; no new off-by-default setting; no edit pricing path changes.

6.
No `{goal:...}` tag on `T-6617` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L760)).
goals: none further away

CHECK: PASS WITH FIXES
