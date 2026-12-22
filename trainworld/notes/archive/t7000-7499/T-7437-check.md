1.
VERDICT: simplest
- Replaces per-bundle pair solving and the crossing-search fallback in [order.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7428/trainworld/sim/src/track/places/order.rs#L331-L383) with one stay per pair across linked bundles, cut only where their tracks cross (`SAME_TRACK_M`), solved once with `cheapest_sides`.
- Extracts the bundle-to-bundle track walk from [slots.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7428/trainworld/sim/src/track/places/slots.rs#L411-L430) into one shared `runs_on` helper in `bundle.rs`.
- Deletes the old per-bundle solver, vote-gap lean, crossing-search fallback, and duplicated walk; no old path, switch, or save conversion stays.

2. edit time ok
- Runs in the background places layout (not synchronously on an edit, and the new drawing is still off).
- Walks chains once via `runs_on` (already done in `opening_zooms`) and visits each pair's stay once; flags T-7399 to measure how far a line's stay propagates an edit.

3. derived state: none
- `BundleOrder` is computed fresh in `Laid::settle` ([mod.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7428/trainworld/sim/src/track/places/mod.rs#L205-L217)) and nothing is cached or saved across edits.

4. visible: as asked
- The new drawing is off for players; once on, keeping order across bundles and crossing where tracks cross matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L540-L543) Goal. Moving swaps away from stations is parked under "Not asked for". No player text or changelog item.

5. limits: ok
- Stop rules ([T-7437-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7437-plan.md#L116-L121)) compare against "before" in the same run (no fixed speed or memory numbers), keep all constants and test expectations unchanged, remove no penalty/rule/refusal, and add/rewrite 0 track-rule rows.

6. gaps: none
- **Readers:** Verified all symbols and line numbers in the plan's Readers table against `.tw-trees/t7428` (`mod.rs`, `order.rs`, `slots.rs`, `table.rs`, `places_tests.rs`) and confirmed no `app/` readers via `git grep`. (`T-7428` is not yet on master; plan notes to start after it lands and re-read names.)
- **Claims & commands:** Verified `T-7428` figures (`261/285/296/315/333`, `239/22`, `34/11`, `693.5`) against [T-7428.md](file:///C:/Users/anita/projects/maps/.tw-trees/t7428/trainworld/notes/T-7428.md#L16) and [count-groups.json](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7428/count-groups.json#L1), and verified `drawn.mjs`, `draw.py`, `pair.py` exist in `artifacts/trainworld/scratch/t7428/`. Checked every command against [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L271-L335): `agent_cargo.py` (`check`, `test`, `wasm`), `gates.mjs --change feature`, copying via `worker_copy.py`, and running scratch `.mjs`/`.py` by full `scratch/t7437/` path are all allowed. (Minor execution notes: run `drawn.mjs` on the "before" WASM or copy `sim_bg.wasm` to `scratch/t7437/before.wasm` before rebuilding WASM; [pair.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7428/pair.py#L17) hardcodes the `t7428-` prefix.) Budget matches "Trip figures, sim" without `--full` ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L188)), with no game run or timed run.
- **New tests & fixture:** `wasm/places_tests.rs` is exempt under `UNKEYED` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154)) and the cited heading `docs/ui-map.md "High-speed track and lines sharing track"` exists ([ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L248)). Fixture `places_order_reads_past_the_bundle_to_where_two_lines_part` exists ([places_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7428/trainworld/sim/src/track/wasm/places_tests.rs#L896-L911)) and the 2-run stop instruction is present.

## Goals

- goal L3 still untrue: the new drawing is still off for players and later redraw stages (trains, clicks/edits, Traffic, remaining bad places, full test pass, incremental updates) and island-platform coverage remain; held by T-7362 (plus T-7372, T-7425, T-7427, T-7374, T-7433, T-7375, T-7376, T-7399, T-7302, T-7107 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L493-L543)).
- goals: none further away

CHECK: PASS
