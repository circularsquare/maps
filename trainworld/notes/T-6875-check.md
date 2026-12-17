VERDICT: simplest
Folds two slot rules (longest-line + track-component) and two duplicated selection loops ([subzones.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/subzones.rs#L219-L240), [api.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/api.rs#L376-L393)) plus three helpers (`on_train`, `train_reach`, `farthest`) into one per-line rule in `LineSlots`. Keeping `station_components` only for T-409's served pairs ([setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/setup.rs#L503-L506)) is right; uncapping the slots was rightly rejected on quadratic pair cost.

2. edit time risk: single-component metro access lists that previously stayed at 8 (or 9) will now routinely fill to 10 (up to 1.56x station pairs per zone pair; T-1506 measured 1.28x on Tokyo's market pass), making a previously rare 10x10 path common on big-city edits; the plan flags an `edit_bench` NYC run at landing. `set_access` itself stays local (`LineSlots` replaces `on_train` + `train_reach` at the same `O(stops)` cost), provided `LineSlots::pick` tracks covered lines in a small per-call vec like master's `comps` ([subzones.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/subzones.rs#L220), [api.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/api.rs#L379)) rather than allocating `vec![false; n_lines]` per zone/place.

3. derived state: none
`LineSlots` is built per `set_access` call from `net0` and dropped on return ([setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/setup.rs#L408-L410)); the six access lists are already rebuilt every `set_access`.

4. visible: as asked
Fixes the dropped ferry riders and the resulting explorer "Average effective time" gap; leaves renaming the explorer row out of scope and adds no new text or controls.

4b. limits: ok
No fixed speed or memory stop rules (the two stop rules are repro-on-master and the four unchanged slot tests at [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/tests.rs#L2509-L2659)). Replaces the track-component and single longest-line rules, names every case they held up (T-1506, T-4567, T-3483, plus demi's ferry), and keeps the 8/10 and 6/+2 caps.

5. gaps: none
- Readers: `git grep` across `trainworld/` matches the plan's table for `access_list`, `access_options`, `farthest`, `train_reach`, `on_train`, `RIDE_TRACK_MAX` (plus doc comment at [subzones.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/subzones.rs#L145), already in scope), and `station_components`.
- Done command, fixture, callers/tests: `agent_cargo.py test --demand --full` and `gates.mjs --change fix` match `CLAUDE.md`; the four unchanged slot tests and the new loop fixture check out against master vs the new rule (no new off-by-default mode; no edit pricing touched).

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L302-L304) carries no `{goal:...}` tag on `T-6875`. Track (T1–T9), Lines (L1–L4), and Demand/world (D1–D5) are untouched or improved; Performance P2 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L34)) stays within the ~2x step rule ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L111-L113)), with `edit_bench` NYC noted at landing.

CHECK: PASS
