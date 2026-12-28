VERDICT: simplest

1. Simplest model: one shared helper `Service::secs_now` replaces the `derived()` branch in [move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L125-L131) and feeds the new 10th field `set` in [wasm/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L163-L171). Reading `now` from `train_room` instead would race with `movesSeen(version)` ([TrainMove.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainMove.tsx#L129-L130)) and drop game-made (`Gap`/`Auto`) move display.
   rule: A train's move arrows step from and show the offset stored for its future departures, while its timetable column and bullet hover keep showing how that trip actually ran; exceptions: none.

2. edit time ok
   `clamp_moves` ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L394-L427)) calls `move_range` at most 3 rounds per stored move on lines that have stored moves. Calling `secs_now` unconditionally adds one `moves::player` filter and `lattice` lookup per `move_range` call—bounded by the line's own moves, already done when derived moves exist, and negligible beside the `line_trips` and `line_occ` calls right next to it ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L121-L161)). No cross-line scan.

3. derived state: none
   `Service::secs_now` reads `moves` and `lattice` on demand through `moves::secs` ([moves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/moves.rs#L126-L159)), the existing single source of truth; `line_trips` is an on-demand query with no cached copy.

4. visible: as asked
   Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L174-L176): clicks on a departed train's arrows add up and show the stored offset, undo steps back one click at a time, and no new player text is added.

5. limits: ok
   No fixed speed or memory stop rule (stop rule checks only `gap_pass_tests.rs` and `move_train/tests.rs` expected values), no penalty/limit/refusal removed or loosened, and 0 track rule rows added or removed.

6. gaps: none
   - Readers checked: `LINE_TRIP_STRIDE` ([wasm/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L175), [L894](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L894)), `TRIP_STRIDE` ([lineTrips.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/lineTrips.ts#L5), comment in [clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L82)), all `line_trips` Rust test callers ([wasm/move_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_tests.rs#L17-L26) updated to 10; [blueprint_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#L310) uses `line_trip_stride()`; [wasm/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L1305) checks `!is_empty()`), and all TS callers (`TrainTable.tsx`, `MareyChart.tsx`, `bridge.ts`) go through `lineTrips()`.
   - Master claims, commands and budget verified: all cited files/symbols/doc headings exist; `T-7883` does touch `move_train.rs` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L321), [T-7883-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7883-plan.md#L58)); `npm run check --prefix trainworld/app`, filtered `agent_cargo.py test`, and one `play.mjs` run on the typical save are worker-allowed ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L1-L25)) and fit the App logic budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118)).
   - Tests: 0 new tests; extends existing [move_train/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train/tests.rs#L139-L158) and [wasm/move_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_tests.rs#L125-L139). No standing game checks or new modes/settings.

## Goals

No goal id in T-8023's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L174)).
goals: none further away

CHECK: PASS
