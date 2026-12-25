VERDICT: simplest

1. **Model & rule**
   - Unifies `via_slot` and `price_slots` into one candidate-line pricing loop, routes waypoints through `commit_line_in` / `commit_order` / `PendingLineEdit::Line` (verified: `quickest_runs` returns `None` when stops are unchanged at [order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L467-L469)), and deletes `ViaSlot`, `via_slot`, `route_via_cand`, `without_plats`, `PendingLineEdit::Via`, `mid` on the edit path, and `viaRoute`/`ViaRoute`/`viaWhy` with no old path kept beside it (`UntilClosed` stays only for load/track repair in `relay_broken` and `mend.rs`).
   - rule: Adding, moving, or removing a waypoint or stop picks the quickest route, building crossovers that save over 20 s while editing stops (with the planned price shown before leaving) and only needed crossovers from a panel, preferring existing track before asking when Auto-build is off, and placing unreachable waypoints as broken; exceptions: a hop already at 4 waypoints is refused (`ViaFull`) — keep; a waypoint added from a row whose run cannot reach it on one-way track while the other run can is refused (`OneWayReach`) — keep; adding from a waypoint row fixes the slot right after it (R53) — keep; panel edits outside Edit stops lay only needed crossovers (still offering a detour crossover at 1.5x length or 2 min saved) — keep.

2. **edit time ok**
   - No whole-world scan inside a loop; B1 step 6 actually removes the `0..net.edge_count()` scans in `build_pending_line` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1342-L1350), [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1383-L1391)).
   - `price_slots` gains `via_slot`'s rising limit (+60 s, +600 s, none), `StopMemo.pick` is extended to waypoints so clicks reuse hover picks, and B1/B2 are gated by `edit-work.mjs` against master in the same run.

3. **derived state: none**
   - `StopMemo.pick` and `StopMemo.outcome` already exist ([world.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L435-L438)) and keep the same drop points ([kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L509), [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L91)). Landing C's `editing_stops` flag on `TrackApi` is edit-message input context, included in both memo keys.

4. **visible: as asked**
   - Every visible change matches Anita's 12-24 answers (waypoints act as stops; out-of-reach waypoint goes in and breaks the line; time-saving crossovers only in Edit stops with planned price shown, panel edits lay only needed ones; Auto-build off prefers existing track for stops too). The unasked Auto-build-on <= 20 s / 1.5x offer question is kept out of the build and already in [asks.json](file:///C:/Users/anita/projects/maps/trainworld/notes/asks.json#L5-L7).

5. **limits: ok**
   - Stop rules compare against master in the same run (`edit-work.mjs`, plus `hover2.mjs` and `loop-hover.mjs`); no fixed speed or memory limit.
   - Removing `issues.viaRoute` affects line-edit waypoint placement (not track drawing or station placement; no rows in [edit_table_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edit_table_tests.rs)). Removing `keeps_back`/`had_back` explains what it checked and preserves any check missing from `route_base`/`on_track_ok`.
   - 0 track rule rows added, removed, or reworded (only R53's code and check cells change).

6. **gaps: two small fixes needed for Landing C**
   - All 9 reader rows in section 7, all cited tests, doc headings, scratch scripts ([hover2.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7777/hover2.mjs), [loop-hover.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7744/loop-hover.mjs), [count.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7724/count.mjs)), `long-waypoint` ([edit-steps.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/edit-steps.mjs#L446)), `moveVia`/`lineOneWay` missing `lineStops` ([editTraits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/editTraits.ts#L126), [editTraits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/editTraits.ts#L168)), `worker_allowlist.py` permissions, budget rows, R53 test count (3 -> 5, naming existing unnamed `t7618_a_waypoint_click_builds_what_its_hover_showed` plus 1 new `REFUSE_PLACES` test), and the 2-run stop instruction ([T-7727-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7727-plan.md#L141)) check out.
   - **Fix 1**: Add [protocolState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolState.ts#L797-L820) (`FromClock` `"edited"` / `CrossoverFinalize`) to "Production files" — Landing C needs it to pass `crossovers_to_build`'s planned count and price from `clock.worker.ts` to `clockClient.ts`/`world.ts`.
   - **Fix 2**: Note in C step 1 that `MidRun::UntilClosed` still lays turnbacks (`Candidates::turnbacks()`) and `lay_far_end` after closing on existing track ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L125), [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L750)), so C's panel-edit gate in `lay_edit`/`lay_input` must stop those too once `existing` closes.

## Goals

- Task `T-7727` has no `{goal:...}` tag in its head ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L741)).
- goals: none further away (`ViaFull` and `OneWayReach` are existing waypoint refusals previously reported under `LinePath`/`ViaRoute`, not new refusals on track drawing or station placement; Track 6 is improved by relocating waypoints across crossover splits and landing T-7785 before B2).

CHECK: PASS WITH FIXES
