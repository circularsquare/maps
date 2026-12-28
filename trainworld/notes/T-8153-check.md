1.
VERDICT: simplest
Eliminating id order from `line_run_rows` and `alt_ends_in` so every track column carries the piece's slot (`Tracks::slot_of`, [tracks.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tracks.rs#L539)) fixes the mismatch at the source, removes the id-order conversion in [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L272-L277) and [crossover_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossover_tests.rs#L759-L761), and removes `runsOnTrack`'s duplicate row walk in [runRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/runRows.ts#L184-L190). The unused id-order getters `line_path_tracks` / `line_back_tracks` are given a named follow-up because [edit-steps.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/edit-steps.mjs#L399) runs against both tree and master.
rule: Clicking a track of a multi-track piece lists the lines whose trains run on that track, matching the station panel and the trains drawn on it; exceptions: none.

2. edit time ok
[runrows.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/runrows.rs#L35-L37) and [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L452-L453) drop per-entry `Vec<TrackId>` allocations in favor of `slot_of`; [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1109) uses `slot_track` ([gap.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/gap.rs#L51-L54)) only on terminal alt rows; no scan, cache invalidation, or per-edit work is added.

3. derived state: none
`runTracks` already caches its per-piece map in a `WeakMap` keyed by immutable `RunRows` ([runRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/runRows.ts#L151-L170)); `runsOnTrack` delegates to it and [TrackInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrackInspector.tsx#L155) already calls `runsOnTrack`.

4. visible: as asked
Only "Lines here" in `OneTrackPanel` changes to list the picked track's own lines, matching the station panel and drawn trains; no in-game text or other visuals change.

5. limits: ok
No fixed speed/memory stop rules, no removed/loosened penalties, limits, or refusals, and 0 new or rewritten track rule rows.

6. gaps: none
- Readers verified: `runRows` track column is read by `runTracks` / `runsOnTrack` ([runRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/runRows.ts#L154-L190)), `lineTrainSpeeds` (where stroke `rail` is `slot + 1` per [networkEdges.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L603-L604)), `TrackInspector.tsx:155`, and order-invariant `repeatedEdge` ([repeatTrack.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/repeatTrack.ts#L10-L18)); `alt_ends_in` rows' track column is read only by [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1108-L1109) and the two named tests in [crossover_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossover_tests.rs#L754-L762) and [crossover_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossover_tests.rs#L1506-L1518).
- Master claims & allowlist verified: fault is present on master; changelog area `track` is valid ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L60)); `agent_cargo.py test|wasm`, `npm run check --prefix trainworld/app`, `gates.mjs --change fix`, `play.mjs`, and `changelog.py add` are all worker-allowed per [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L273-L381); budget matches App logic + Rust tests.
- Tests & fixtures: extends `t4814_by_track_return_sends_back_rows` (named in R37, [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L181)) on existing `four_tracks()` ([trackdraw_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/trackdraw_tests.rs#L13)); updates `t4811_a_loop_terminal_sends_run_1_round_the_loop` ([runrows_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/runrows_tests.rs#L192-L193)); game check uses `player-typical.save` piece 177 with master's result stated ([notes/T-6212.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6212.md#L10-L13)).

## Goals
No goal tag in `T-8153` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L124)).
goals: none further away

CHECK: PASS
