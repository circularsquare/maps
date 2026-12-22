VERDICT: simplest
Deleting the straight-axis rule in both app and sim with no concourse replacement, folding the anchor `platform_line` fix into the same landing, and converting straight-only pairs on old saves once on load into existing `Network::links` is the simplest model. Folding `platform_line` ([building.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/building.rs#L252-L275)) is necessary here: anchors have 0 ports and currently hit the `0 =>` straight-line arm, so without it the sim would still run the straight rule on every station placed today and `keep_straight_joins` would miss curved anchors on old saves (requiring a second save level later).

2. edit time ok
Load conversion (`keep_straight_joins`) runs once on load below `STRAIGHT_COMPLEX_LEVEL` via `mem::take` on `straight_old`, never on edits, trials, or previews. On edits, `Shape.line` ([complexes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/complexes.rs#L61-L108)) is still lazy per station and gated by `a.reach + b.reach + PLATFORM_GAP_M * k`, and the common anchor case stays inside its own piece with no `platform_walk_from`. Asking the orchestrator for an `edit_bench` NYC comparison against master covers the extra curved-anchor line evaluations.

3. derived state: none
Complexes stay derived on both sides; converted joins are stored once in `Network::links`, and `Network.straight_old` is a transient load-only flag cleared by `mem::take` in [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L47-L53) (matching `unmarked_branches`).

4. visible: as asked (with converted passages' upkeep/2 m/s walk pending her answer)
Matches Anita's 12-20 decision ("straight segment: delete"); curved stations already shown as one complex on the map now also join in demand once `platform_line` follows anchor curves. Minor wording note: "never charged to build" holds for constructed stations ([costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L408-L411)), whereas a converted link touching an unconstructed blueprint station would be included in `passages_cost(false)` ([costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L556-L562)) when that blueprint is later constructed.

4b. limits: ok
No fixed speed or memory stop rules (all stop rules compare against master in the same run), no penalty/rule/test limit removed, and 0 rows in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md) added or rewritten.

5. gaps: none
All gaps from [T-7290-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7290-check.md) are closed:
- **Load conversion layer & order:** moved to Rust in [legacy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/legacy.rs) called from [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L51-L53) right after `home_saved` (before `migrate_runs`, `drop_no_track_stops`, `autofill_in`, `settle_lines`, and `merge_old_stations`, which preserves node ids and links), covering `TrackApi::load`, `held-saves.mjs`, `convert_legacy_saves.mjs`, `demand_mem.rs`, and Rust tests. Two-pass order (constructed first, then all) handles blueprint bridges for demand.
- **Save level:** [BASE](file:///C:/Users/anita/projects/maps/trainworld/sim/save-levels/BASE) is 59 with 46 `*.level` files, so `T-7290.level` gives `LEVEL = 106`; `STRAIGHT_COMPLEX_LEVEL`, the `LEVEL >=` assert ([save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L436-L470)), and `agent_cargo.py wasm` are all specified.
- **Readers & cleanup:** verified by `git grep` across `straightOffsets`, `platformOffsets`, `nearEnough`, `buildComplexes`, `Rec.seg` ([complexBuilder.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/complexBuilder.ts#L53-L501)), `Shape.straight`, `near_shapes`, `near_enough`, and `platform_line`. Keeping the no-`line` fallback inline in `platformOffsets` ([complexes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/complexes.ts#L45-L47)) preserves BRT/port stations and all check scripts.
- **One implementation note (non-blocking):** in [building.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/building.rs#L233) `platform_line`, guard an empty `anchor_keys(n, e)` as `platform_way_in` does ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1275-L1282)) so it cannot index empty keys.
- **Done command & fixtures:** complete (`agent_cargo.py test --full`, `wasm`, `npm run check`, `station-complexes.mjs`, `incremental-complexes.mjs 5`, `held-saves.mjs`, `gates.mjs --change delete`, plus cross-save scratchpad check).

6. goals: none further away
`T-7290` carries no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1015-L1018). The plan introduces no new refusal or rollback and moves no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) further away.

CHECK: PASS
