1.
VERDICT: simplest
Reuses the existing road-tile path (`Network::priced` -> `drain_priced` -> `Kept::refresh` + `Touched::note_edges`) and deletes `blueprint_cost` from WASM and terrain's share of `repriced`, leaving no parallel path.
rule: Ground that lands names the edges whose price it moved, and nothing else is priced or read again; the kept money (`wasm/kept.rs`) is the one owner of the running price; exceptions:
- water masks still set `repriced` (whole line read) because a line's row holds its longest water stretch (`line_water_m`) — **keep** (lands once per zone; removing it would lose live water-length updates on lines without a separate water-to-line namer).
- blocks refused by `drop_terrain` stay loaded (230 KB each) even if their track is later deleted, until the next game opens — **keep** (avoids re-scanning edges on every batch past 300 blocks).

2. edit time ok
Nothing is added to edit paths; removes the whole-network `StateRows` walk on terrain batches (and stops a built-only terrain repricing from leaving `repriced` set for the player's next edit), replaces two whole-network `blueprint_cost()` scans with `Kept::costs()`, and stops `trimBlocks` from re-scanning edges for refused blocks past 300.

3. derived state: `refusedBlocks` set in [clockGround.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L274-L278), refreshed/cleared in `newModel` ([clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L216)) and `openNetwork` ([clockGround.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L804))
Recomputing it via `drop_terrain` on every batch scans all edges once `blocksIn.size > 300`; a stale entry only holds 230 KB until the next game opens. Existing `Kept` ([kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L29-L51)) uses exact `i128` `Fx` sums so it cannot drift over batches, refreshes stations whose spread reads a repriced edge's terrain via `spread_readers` ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1914), [kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L627-L646)), and `ensureBlocks` has no `await` between `before` and `after` so undo/redo cannot interleave.

4. visible: as asked
Same prices to the cent; only shorter freezes when terrain loads around blueprints.

5. limits: ok
No fixed speed or memory stop rule (judged against master in the same `edit-work.mjs` run); no penalty, refusal, rule, or test limit removed; 0 track rule rows added or rewritten.

6. gaps:
- **`refusedBlocks` not cleared when opening another save**: [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L382) calls `openNetwork` ([clockGround.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L804-L806)), which reuses `cs.api` via `load(cs.emptyTrack)` without calling `newModel` ([clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L204-L223)). Clearing `refusedBlocks` only in `newModel` contradicts the plan's "stays until the next game opens" and leaks old saves' blocks; clear it in `openNetwork` too (and clear `roadsBefore` there as well).
- **New Rust test will fail `checks/track-rules.mjs`**: `wasm/tests/ground_tests.rs` is not in `UNKEYED` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L147)), so adding `#[test] fn a_terrain_block_reprices_only_its_own_track` there without a `docs/track-rules.md` row fails `unnamedNewTests` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L165-L167)) in `gates.mjs`. Fix: place the test in an `UNKEYED` file such as `wasm/keeps_tests.rs`, add `ground_tests` to `UNKEYED`, or extend `terrain_reprices_blueprints_and_spares_bored_tunnels`.
- **Test-only `blueprint_cost` visibility**: [remap_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/remap_tests.rs#L7) (and line 31) calls `a.blueprint_cost()` from outside `track::wasm`, so making it `#[cfg(test)]` in [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L405) requires `pub(crate)` rather than `pub(super)`.
- **`edit-steps.mjs` `ground` step across master and tree WASM**: [edit-work.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/edit-work.mjs#L88) runs the tree's [edit-steps.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/edit-steps.mjs#L58) against both master's WASM (which has `blueprint_cost()`) and the tree's WASM (which removes it). The `ground` step should call `a.blueprint_cost ? a.blueprint_cost() : Math.max(a.costs()[0] - a.costs()[1], 0)` so it runs on both builds and compares the real change.
- **Minor (`ensureBlocks` when `laid === 0`)**: [clockGround.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L242-L270) also runs for already-loaded blocks needing tint bytes; skipping the `unbuiltCost(a)` calls when no new block is added avoids unnecessary `costs()` work on pans.
- **Verified**: all other readers match (`repriced` only in [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L34-L82) and [ground_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/ground_tests.rs#L135-L139); `blueprint_cost` in app only in [clockGround.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L247-L635); `ClockNode` holds no price; terrain changes no levels or line rows; an edge spanning two blocks re-samples whole on each block; `kept_check` and [incremental-state-rows.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/incremental-state-rows.mjs#L359-L366) compare `costs()` against `total_and_built_cost` after every step; all commands pass [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L274-L310) and fit the Edit speed budget row).

## Goals
No goal tag in T-7737's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L224)).
goals: none further away

CHECK: PASS WITH FIXES
