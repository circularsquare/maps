No undo/redo miss found in [T-7692-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7692-plan.md).

- T-7692 adds no fields to saved data, `LineData`, `Op`, `Rates`, or `Owed`/`RunSnap`, and changes nothing in `world/history.rs`.
- `Run.motion` replaces `Run.tram` with the same lifecycle: rebuilt inside `build_run` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L74)) whenever a line is rebuilt (every `Op::Line` pushes `id` to `touch.lines` at [edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L644); `fast` is compared in both `same_service` and `same_route` at [net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L690-L712)).
- `same_track` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L778-L781)) switches from `a.tram == b.tram` to `a.motion == b.motion`, so `update_mirrored` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L984)) will not reuse a profile built with a different `Motion`.
- `CycleInput`/`CycleRuns` and `profile::Stretch` are ephemeral per search/hop, and `set_line_fast` ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L315-L319)) goes through `Op::Line` and `commit_edit` (which settles owed work first at [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L116)).
- An undo during owed work (`take_back_local`, `step_local`, or restarting from `Owed::snap`) and undo after `Construct` (`HistoryMode::Final`, [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L141-L144)) behave as on master.
- `timing.rs` `Built::prof` and `CycleInput`'s `path_tram` difference are already noted in the plan, and all four `TrainSpec` rows stay at `accel: 1.0, brake: 0.9`.

MISSED: none
