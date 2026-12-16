VERDICT: simplest
- Replacing the deferred whole `mapPatch` (`namePatchSoon`) with an inline node-only `namePatch` in `stationName` deletes the timer and its two counters (`patchesBuilt`, `built`, `touchedSinceRead` in [clockPatch.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatch.ts#L24-L31) and [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L122-L128)) and stores nothing new.

2. edit time ok
- Removes a full `mapPatch` per late name (`movedPaths` -> `peek_changed_lines`, edge rows, `rail_polylines_of`, drawn points). `namePatch` only reads `peek_touched`, `edges_info_of` on touched edges, `nodes_info_of` and `nodeSetsOf` ([stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L647)) on the touched/named nodes, and incremental `cxb.patch` (provided `PATCH_MAX` is guarded; see gaps).

3. derived state: none
- No new derived state; `clickWorld` remains the page's patched copy ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L808-L845)), and `nameOwedStations` already owns `owed` ([clockNames.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockNames.ts#L12-L50)).

4. visible: as asked
- Later clicks on running track no longer wait behind the prior station's name patch; station names and the station tool's "km from" tag behave as before; no new player text.

4b. limits: stop rule uses a fixed speed number (`11 ms`) and checks a deleted lap name
- [T-6675-plan2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6675-plan2.md#L116-L117) sets a fixed `11 ms` limit on `name patch` instead of comparing with master in the same run.
- Deleting `namePatchSoon` deletes `lapped("name patch", ...)` ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L126)); the inline `namePatch` will run under the `stationName` lap ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L222-L236)). Fix the stop rule to assert no `name patch` lap in the tree and compare the tree's `stationName` lap against master's `name patch` + `stationName` in the same run.

5. gaps: `patchNames` subset bug, missing `PATCH_MAX` guard, and `nameOwedStations` zero-named case
- Readers table verified by `git grep`: `nameOwedStations`, `namePatchSoon`, `patchesBuilt`, `built`, `touchedSinceRead`, `touchedRows`, `patchedSince`, `clickRunOf` all match master; `ans?.ms?.patch` is already sent ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L748-L761)); no new off-by-default setting; no post-edit pricing/charging step.
- **Complex folding gap (`patchNames`)**: [stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L806-L845) (`rowOf` at `:820`) assumes `nodeIds` contains every node changed since the last state read and falls back to `this.nodeRows` for other complex members. If two stations are placed in the same complex before a full state read (or a complex neighbor was edited since the read), calling `touchedNodes` with only `nameOwedStations`'s ids omits the other newly placed station from `g` (`this.nodeRows.get(id)` is `undefined`), producing wrong `name`/`hub` and tripping `?patch=check` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L850-L891)). Fix: since `namePatch` already calls `api.peek_touched()`, pass `t.subarray(1 + ne)` (with `goneNodes` for any non-live ids) to `touchedNodes` instead of only the named subset.
- **Missing `PATCH_MAX` guard**: [T-6675-plan2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6675-plan2.md#L47-L50) checks `t[0] === ALL` but omits `t.length - 1 > PATCH_MAX` ([clockPatch.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatch.ts#L41)), so after a big edit `namePatch` would still call `edges_info_of` on >2,000 edges.
- **Zero-named guard**: in [clockNames.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockNames.ts#L45-L50), `nameOwedStations` must return `[]` when `api.name_new_stations(...)` returns `0` (e.g., station deleted or already named before `stationName` arrived; [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L549-L560)).

6. Goals
- goal P1 still untrue: later clicks on Asia still wait on the click's own `mapPatch` (128-144 ms), settle pieces, `previewStation`, and full page/network work on big saves; held by T-4442 (plus T-6657, T-6673).
- goals: none further away.

CHECK: PASS WITH FIXES
