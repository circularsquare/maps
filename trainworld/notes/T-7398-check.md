1.
VERDICT: simplest
- One stored table row per polyline point (seven moves, seven shares, one swap zoom) with joints fixed during `chain_order` easing instead of post-hoc `bridges` repair, and single-to-double easing folded into the stored move ([T-7398-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7398-plan.md#L15-L24), [T-7398-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7398-plan.md#L54)).
- Deletion plan is complete: `bundle_probe`, `_gap_px`, `black_box`, `NEARER_*` (if the new order rule stays), and the tests' duplicate `lay_out` go here; `constant_place`/`line_places_of` go in T-7373, and the old drawing plus `?places=1` go in T-7302 ([T-7398-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7398-plan.md#L78-L82), [T-7302-build-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7302-build-plan.md#L149-L158)).

2. edit time ok
- Nothing in T-7398 runs on an edit, trial, preview, or load; `clockMain.ts` still calls `line_places_of` until T-7373 ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L477)).
- Easing walks each chain once and the pipeline takes a list of bundles so T-7399 can scope edits ([T-7398-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7398-plan.md#L53), [T-7398-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7398-plan.md#L91)).

3. derived state: none
- The WASM export returns the packed rows and table with nothing cached or kept between calls; T-7373 decides ownership ([T-7398-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7398-plan.md#L92)).

4. visible: as asked
- Nothing is wired into the app's drawing yet; no player-visible change, string, or changelog item ([T-7398-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7398-plan.md#L84-L88)).

5. limits: ok
- The timing stop compares Rust's median against today's drawing (packing off) in the same run on both saves, with no fixed ms/MB cap ([T-7398-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7398-plan.md#L117)).
- Dropping `NEARER_*` replaces the capped lean with a stricter rule gated on NY counts and Woodside's test ([T-7398-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7398-plan.md#L30-L32)); the one removed test check (`bundle_probe` length in `places_chains_hits_and_strands_independent_of_row_direction_on_curve`, [places_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7370/trainworld/sim/src/track/wasm/places_tests.rs#L209-L215)) goes with the deleted function. Track rules: 0 rows added, removed, or rewritten.

6. gaps: none
- **Readers & claims verified:** All readers of `bundle_probe`, `LINE_LAYOUT`, `order_bundles`, `NEARER_*`, `bundled_middles`, `own_looks`, `places_px`, `opening_zooms`, `ease_singles_to_doubles`, `line_place_layout`, and `line_places_of` match master and `.tw-trees/t7370` ([bundles.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7370/trainworld/sim/src/track/wasm/bundles.rs#L10-L136), [places.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7370/trainworld/sim/src/track/wasm/places.rs#L21-L26), [places_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7370/trainworld/sim/src/track/wasm/places_tests.rs#L8-L931), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L293), [railPolylines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/railPolylines.ts#L204-L234), [code-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/code-map.md#L97)). Numbers from 1b match [T-7370.md](file:///C:/Users/anita/projects/maps/.tw-trees/t7370/trainworld/notes/T-7370.md#L61-L74), `notes/T-7372-plan.md` does not exist, and the Warsaw save and Woodside reference PNG exist.
- **Commands & allowlist:** Every command in [T-7398-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7398-plan.md#L120-L128) (`agent_cargo.py check|test`, `worker_copy.py`, `agent_cargo.py test --save` into `scratch/t7398`, `bench_hold.ps1` with `perf_bench.mjs build . --label t7398` and scratch `time.mjs`, scratch picture script, and `gates.mjs --change feature`) is allowed for Claude/Gemini workers by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L271-L360), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L649-L696), [worker_copy.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_copy.py#L14-L31), and [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L964-L974). Budget matches "Trip figures, sim" without `--full` plus the stage timing ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L188)).
- **Track tests, fixtures & game checks:** `wasm/places_tests.rs` is exempt under `UNKEYED` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L153)); all five named fixtures exist in `places_tests.rs` and the 2-run stop instruction is present ([T-7398-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7398-plan.md#L108)); no game checks run. (Launch waits for T-7370 to land, as noted at [T-7398-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7398-plan.md#L5).)

## Goals
goal L3 still untrue: T-7398 only builds and exports the places table in Rust without widths or wiring it into the game's drawing; held by the split-off widths task (1c2), T-7399, T-7373, T-7374, T-7375, T-7376, T-7302, and T-7362 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L31), [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L516-L550)).
goals: none further away

CHECK: PASS
