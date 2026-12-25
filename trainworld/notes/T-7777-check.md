VERDICT: simplest

1. **Simpler model / rule**
   - Landing 1 is the simplest model that gets the ~30x speedup now without waiting on T-7447, T-7724, and T-7744 for T-7727 B: it reuses `HopBounds::scoped` and `cycle_floor` already on master, and `cuts_of` is a private lookup inside `DerivedEdges` with one writer (`recut`). No old path stays alongside it; T-7727 B later deletes `via_slot`'s loop (`notes/T-7777-plan.md:53,62`).
   - Size of Landing 1 (~40 lines across `vias.rs` and `derived.rs`, ~60 min) is right.
   - rule: A waypoint goes in the hop and position that gives the quickest round trip (ties go to the earlier hop, run 0 before run 1), unchanged from R53; exceptions: none.

2. **Edit time**
   - edit time ok
   - Landing 1 skips places whose `cycle_floor` exceeds the best time found, shares `HopBounds` tables across all places (instead of rebuilding them per place), and replaces two binary searches over all world cuts in `cuts_of` (`derived.rs:347-352`) with a direct per-piece lookup. `recut` (`derived.rs:319-338`) only runs on station edits/loads and already sorts `dedges.cuts`.

3. **Derived state**
   - derived state: `cuts_of` per-piece index inside `DerivedEdges` (`sim/src/track/derived.rs:82-98`), refreshed only in `recut` (`derived.rs:319-338`).
   - Cannot go stale in any edit, undo, trial, or load: `dedges.cuts` is private to `derived.rs`, `recut` is its sole writer (`net/derive.rs:162`), and every edit, undo (`world/history.rs:1512`), load (`world/load.rs:95,199,285,546,566`), and remap (`world/remap.rs:558`) either calls `derive`/`derive_trial` -> `recut` or clones/defaults `DerivedEdges` with `Network` (`net/store.rs:66`). (Implementation detail: make sure `recut` clears a piece's span/entry when its last cut is removed.) Storing per-piece spans or `Vec<Vec<...>>` is simpler and faster than recomputing binary searches in `part_nodes` on every search step.

4. **Visible changes**
   - visible: as asked ("lets try to fix those long waits" — same routes, sooner; no new strings, no rule row changes).

5. **Limits and rules**
   - limits: ok
   - Stop rule compares `long-waypoint` and `busy-waypoint` against master in the same `edit-work.mjs` run (`< 1/4` of master, no other step higher); no fixed seconds/memory stop rule, no penalty/refusal/test limit removed, 0 track rule rows added/reworded/removed (D4, R53, D1 quotes match `docs/track-rules.md:109,113,142`).

6. **Gaps**
   - gaps:
     1. **Landing 1 — `via_slot` search bound `ub` and tie-breaking (`sim/src/track/wasm/vias.rs:269,279`)**:
        - Missing return run (`!b.0`) and blueprint trips (`b.1.past`) stay safe because `best.as_ref().filter(|b| b.0).map_or(f64::INFINITY, |b| b.1.search_limit())` stays `f64::INFINITY` (`net/cycle.rs:537-539`).
        - **Fix needed**: On master, `ub = b.1.search_limit() - 0.001` (`vias.rs:269`) is only valid because candidates are tried in original order (a later candidate never wins a tie). Once sorted by floor, an earlier candidate `i < b.i` can be tried after `b` and tie within `0.001` s (`c.secs <= b.1.secs + 0.001`). Because `route_cycle_under` filters strictly `cy.cost_s < ub` (`net/cycle.rs:1490`), passing `limit - 0.001` (or `limit`) would wrongly prune it. Fix: break at `floor > limit + 0.001` (matching `platforms.rs:979`), pass `ub = limit + 0.002` when `i < b.i` (and `limit - 0.001` when `i > b.i`), break ties within `0.001` s by `i < b.i` at `vias.rs:279`, and gate the floor sort/break on `bound_mode() != Bound::Off` (matching `platforms.rs:909,973`) so `vias.rs:294-301` (`Bound::Check`, default in tests at `net/cycle.rs:1417`) verifies equivalence against today's exact unsorted/unpruned loop.
        - **Floor soundness check**: `cycle_floor` cannot exceed real price for waypoints on open lines with one-way stations or existing waypoints because `via_slot` passes `cand` with exact `d.runs` and `cand.vias` into `CycleInput::filled` -> `cycle_floor` (`net/aims.rs:289-306`), which runs the same `append_layers` + `stretch_lends` + `build_aims` (`net/aims.rs:210-252`) that steers `Pass::new` (`net/cycle.rs:810-824`). On loops, `cycle_floor` returns `None` on master today (`unwrap_or(0.0)`), and after T-7744 sums each lap's `build_aims` floor (even with `no_partway`, which only restricts routes and can only raise real cost).
     2. **Landing 1 — done commands and budget (`notes/T-7777-plan.md:77`, `CLAUDE.md:116`)**:
        - Missing `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` before `edit-work.mjs`.
        - `node trainworld/checks/edit-work.mjs <tree>` without `--saves` runs both `typical` and `big` (`checks/edit-work.mjs:255`), which exceeds the `Edit speed` budget row (`CLAUDE.md:116`: `--saves typical`, leaving `big` out until T-7775). On `typical` (lines <= 36 stops), `< 1/4 of master` for `long-waypoint` / `busy-waypoint` was not measured; either run `--saves typical` in the worker (and check `< 1/4` on `big` at landing alongside `route_compare.mjs`) or explicitly approve `big` in the brief. All listed commands (`agent_cargo.py test --full`, `agent_cargo.py wasm`, `edit-work.mjs`) are allowed by `tools/worker_allowlist.py`; `artifacts/trainworld/scratch/t7735/route_compare.mjs` and `t7724/many.mjs` both exist on disk.
     3. **Shared files with in-flight/queued tasks**:
        - **T-7447** (`net/cycle.rs`, `wasm/turns.rs`): no overlap with Landings 1, 2, or 3.
        - **T-7724** (`net/aims.rs`, `perdir.rs`, `wasm/stop_places.rs`, `wasm/platforms.rs`): no overlap with Landing 1 or 3; shares `wasm/stop_places.rs#best_runs` with Landing 2 (noted in plan).
        - **T-7744** (`net/aims.rs`, `net/cycle.rs`, `wasm/stop_places.rs`): no overlap with Landing 1 or 3; **shares `wasm/stop_places.rs#best_runs` with Landing 2** (not noted in plan).
        - **T-7727 B** (`wasm/platforms.rs`, `wasm/stop_places.rs`, `wasm/vias.rs`, `wasm/turns.rs`, `crossovers.rs`): shares `wasm/vias.rs#via_slot` with Landing 1 (noted; B deletes it) and `wasm/stop_places.rs#best_runs` with Landing 2.
     4. **Landing 2 note (before it is launched)**: `net.joined(station, d.stops[0])` (`net/paths.rs:471-508`) only walks `ports_at` / `piece_nodes` between those two nodes — it does not check complex stand-in members of `station`/`d.stops[0]` and does not traverse `bp_hosts` (blueprint junctions on a host piece). Short-circuiting on `!joined` alone could skip a reachable stop.
     5. **Landing 3 note (before it is launched)**: `OneRead` (`app/src/workers/oneRead.ts`) is also used by `app/src/map/stopMarkers.ts:42,469,557,1438` and `app/src/map/trackReach.ts:7,27` (not listed in Readers); removing `POLL_LOST_MS` affects all three. Also the Landing 3 game check ("point at line 35, move on, click") has no master result recorded yet.

## Goals

- Task head tag (`trainworld/TASKS.md:193`): no `GOALS.md` goal id is listed in `T-7777`'s head tag (only `[P1]` and `{L:edit-speed}`).
- goals: none further away

CHECK: PASS WITH FIXES
