# T-8397: Spread equal lines across both tracks when a line leaves

## Scope
Split tied lines only at passing stations a built rail line just left (deleted, rerouted, or shortened). Like lines that never had an express stay as they are, loading a save changes nothing, and `t7403_locals_use_passing_tracks_built_later` stays as it is. Picked platforms, platform lists, waypoints, blueprint lines, and all-ending stations stay untouched; if both tracks are already used, nothing moves.

## Rule wording for Anita
R117 (`trainworld/docs/track-rules.md:142`): At a passing station, unpicked stops use passing tracks, except the fastest of several; when a line leaves equal lines on one track, half move to the other.

## Steps (rebase worktree on master after T-7193 lands; paths under `trainworld/sim/src/track/`)
1. **Measure first on big save:** On `checks/player-saves.json` (`big`), count how many stops deleting each built rail line would move at passing stations it leaves (and max per delete). If none on `big` moves any stop, measure a synthetic corridor (express + locals over passing stations) instead; if any single delete moves too many lines (> 20) or slows `edit-work.mjs` `delete-line`, stop and propose a cap before coding.
2. `world/reroute.rs:279-281`: pass `&frozen.built` into `passing_stations_touched`, returning `(outer, left)`, and pass `&left` to `outer_plat_ops`.
3. `passing.rs:144-189` (`passing_stations_touched`): in the `inv` loop (`:156-172`), handle `Op::RestoreLine { id, data: Some(old) }` for built rail lines (`old.bus.is_none() && old.ferry.is_none() && was_built.get(*id as usize) == Some(&true)`). Walk `old.path`/`old.back` edges to stations (`:181-184`); if `!net.line_ok(*id)` (deleted) add all to `left` and `stations`, else if `lines.contains(id)` (rerouted/shortened, excluding renames) add those absent from the line's new `path`/`back`. Filter `left` with the `:187` built-passing predicate.
4. `passing.rs:293-302` (`move_stops`): extract `waypoint_fixed(net, d) -> HashSet<(u32, u8)>` so `outer_plat_ops` can filter before picking movers.
5. `passing.rs:191,252-254` (`outer_plat_ops`): take `left: &[u32]`. In the equal-rank branch (`:252-254`), `continue` unless `left.contains(&n)` and `let Some(inner) = inner`. Count users on `outer` and `inner`; if one is 0 and the other has `k >= 2`, filter stopping lines on the full platform to `Pin::Auto && lit == 0 && !waypoint_fixed` *before* taking the first `k / 2` in line-id order, queuing to `inward` (to `inner`) or `pending` with `outside = vec![]` (to `outer`).
6. `wasm/saves.rs:141` (`move_off_through_tracks`): pass `&[]` for `left` so loading a save changes nothing.
7. `trainworld/docs/track-and-service.md:1157,:1162`: rewrite "Deleting a line leaves the others in place" and "Equal lines keep their platforms if all tie" to state that deleting, rerouting, or shortening a built line re-sorts passing stations it left and splits tied lines stacked on one track across both. Update `trainworld/docs/track-rules.md:142` with Anita's approved R117 wording.
8. Add one changelog item (`area: track`) in `trainworld/changelog/next.json` via `venv/Scripts/python.exe trainworld/tools/changelog.py add`.

## Tests (`trainworld/sim/src/track/wasm/passloop_tests.rs`)
- In `misplaced` (`:269-286`), call `a.w.derive_pending();` after `set_line` (`:285`) so `touch.route_lines` (`net/edit.rs:709`) does not leak into the next edit. Replace the line-delete setups in `cosmetic_and_blueprint_edits_leave_a_lone_express_inside` (`:196-206`) and `planned_crossover_cut_keeps_the_express_inside` (`:240-257`) with `misplaced(&mut a, fast, &[(b, false)])`.
- Keep R117 at 5 named tests (`checks/track-rules.mjs:11`): add a subcase called from `t7193_which_stops_move_at_passing_stations` (`:169`), copying `straight_on(api_rich_side(rh), 2, 8000.0, ...)` (`:73-78`) for both running sides (if it doesn't reproduce in 2 runs, stop and report the shape you need). Cover: (1) express + 2 locals -> delete express -> 1 local moves to inner, `StopMoved` reported, undo restores both on outer, redo splits; (2) express shortened/rerouted off B splits the 2 locals; (3) lowest-id local has a waypoint at B -> the other local still moves; (4) both locals pinned -> neither moves; (5) blueprint express deleted -> nothing moves; (6) later edit after split does not swap them. Keep `t7403_locals_use_passing_tracks_built_later` (`:1308-1326`) unchanged.

## Done
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
- `npm --prefix trainworld/app run check`
- `npm --prefix trainworld/app run test:ts`
- `node trainworld/checks/edit-work.mjs <tree> --saves typical`
- `node trainworld/checks/edit-work.mjs <tree> --saves big`

## Production files
- `trainworld/sim/src/track/passing.rs`
- `trainworld/sim/src/track/world/reroute.rs`
- `trainworld/sim/src/track/wasm/saves.rs`
- `trainworld/sim/src/track/wasm/passloop_tests.rs`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/track-rules.md`
- `trainworld/changelog/next.json`
