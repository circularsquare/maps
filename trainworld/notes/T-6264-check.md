VERDICT: simplest
`EDGE_COL`, `NODE_COL`, and `LINE_COL` already exist as the single owner in [infoRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/infoRows.ts#L5-L51); replacing bare offsets in the 15 worker files + 2 unit tests and extending the existing parity test [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L689-L751) adds no new files, abstractions, or codegen.

edit time ok
Every change substitutes a `const` object property lookup (`EDGE_COL.*`, `NODE_COL.*`, `LINE_COL.*`) for a numeric literal inside existing loops; no new scans, allocations, or WASM calls are added.

derived state: none
No new state is stored or cached.

visible: as asked
Pure refactor with identical runtime values; no player-visible change.

limits: ok
No fixed speed/memory stop rules, and no penalties, rules, or test limits are removed or relaxed.

gaps: two small fixes to the Done command (readers and fixture are sound):
- **Done command — empty-network game run:** `node trainworld/checks/boot-smoke.mjs --city nyc` opens `?new=1&city=nyc` ([boot-smoke.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/boot-smoke.mjs#L55)), which has 0 edges, 0 nodes, and 0 lines, so none of the edited `edges_info`/`nodes_info`/`lines_info` loop bodies actually execute. The one game run should load a non-empty save (e.g. `T-007-real-nyc.save`) so the edited worker loops run.
- **Done command — unneeded WASM build:** `sim/src/track/wasm/snapshot.rs` only edits the `#[cfg(test)]` test `t5113_ts_wasm_stride_and_price_parity` ([snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L688-L751)), so `agent_cargo.py wasm` is unnecessary unless the worktree lacks a WASM build.
- **Readers check (no missed production files):** Independent `git grep` across `trainworld/app/` confirms all 15 worker files + 2 test files match the plan (the other `app/src/workers/` callers—`clockFares.ts`, `clockMain.ts`, `clockPanic.ts`, `slots.ts`—only read offset 0 or `.length`). Minor line-range note: the fake-row writes in [clockPatchLines.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.test.ts#L92-L95) are at `:93-95` (plan cites `:88-91`) and in [clockWordPieces.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWordPieces.test.ts#L40-L45) at `:41-45` (plan cites `:37-39`). Standalone `trainworld/checks/*.mjs` scripts also have bare `nodes_info`/`edges_info`/`lines_info` reads, reasonably out of scope.
- **Fixture note:** In [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L733-L748), `add_station` splits the initial edge, so the fixture has >1 live edge and >2 live nodes; the test should look up live `e` (from `:745-748`) and `n0` in `edges_info()`/`nodes_info()` rather than assuming a single-edge/two-node array. No edit-pricing step is added.

CHECK: PASS WITH FIXES
