1. simpler exists: keep `s.lines` on `l.path` so `bandIn` and `rowStrokes` stay aligned with `sp.fwd`, and use `ownPathOf(l.runRows)` only for the service-backed readers (`runSamples`, `rowTails`, `pathTable`, `buildSpeeds`), resolving strokes/windows from `lr` (matching `sp.fwd` by piece/dir, falling back to `onPiece` + `rr.own` windows, as `backPathOf`/`backOffset` already do).
   - The plan's `drawnRow(l)` model is built on a false premise: `line_polylines_in` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L280-L296), [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L437)) builds `sp.fwd` from `net.line_path(l)` (the **new plan**), NOT `svc_geom`. `svc_geom` only sets `LINE_FADED` and emits off-spine old segments as turn branches (`branch >= 0`, `app_entry: -1`, [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L499-L528)).
   - Replacing `l.path` with `ownPathOf(l.runRows)` (old service) at the top of `networkStepsFrom` therefore makes `l.path` disagree with `sp.fwd` in `rowStrokes` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1174-L1183)) and `bandIn` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1006)): `sp.fwd[k]` still returns the new plan's stroke/window/key at index `k`, and trailing old entries get `firstStroke = -1`.
   - It also breaks partly-built rail lines in steady state, where `line_run_rows` ([runrows.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/runrows.rs#L70-L73)) covers only `ls.runs[0]` (built track) while `l.path` and `sp.fwd` cover the full plan including blueprint track.

2. edit time ok
   - WeakMap-cached `ownPathOf` preserves array/row identity for unchanged lines and adds no whole-world scan or cache skip; moving `postDiagram()` after `sendTrips()` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L1011-L1012)) adds no work.

3. derived state: none
   - `ownPathOf` is a WeakMap derivation from `RunRows` (same pattern as `backPathOf` in [runRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/runRows.ts#L37-L53)); nothing mutable to keep in sync after edits.

4. visible: as written, `drawnRow` would leave owed lines' trains misaligned with `sp.fwd` and drop blueprint stretches of partly-built lines from bands and counts; once scoped to service-backed readers only, visible behaviour is as asked.

4b. limits: ok
   - No fixed speed or memory stop rules; no penalties, rules, or test limits removed.

5. gaps:
   - **Core cause / missed owner:** `line_polylines_in` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L280-L296), [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L437)) reads `net.line_path(l)`, not `svc_geom`. Because `sp.fwd` is plan-indexed, `drawnRow` breaks `rowStrokes` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1174-L1183)) and `bandIn` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1006)).
   - **Partly-built lines break Step 5 and steady state:** `line_run_rows` ([runrows.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/runrows.rs#L70-L73)) only includes built running segments, so `ownPathOf(l.runRows)` != `l.path` on partly-built lines even when nothing is owed.
   - **Minor missed readers in table:** `networkMarks.ts:460` (`s.lines` -> `repeatedEdge`), `terminalBays.ts:287,294` (called in `buildState` at [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L670), though `termEnds` is only read by `sendTrips`), `clock.worker.ts:1140,1146` (`postDiagram`), and `backPathOf` callers outside `map/` (`clockClient.ts:848`, `clockPatchLines.ts:66,73`, `clockSnapshot.ts:74,117,552`, `clockWordStations.ts:21`, `stateRows.ts:429,438`).
   - Fixture (`artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save`), `tripAt` ([networkEval.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.ts#L308)), and done commands check out; no new mode/option or edit-pricing change.

6. Goals ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)):
   - goal L4 still untrue: `drawnRow` leaves `rowStrokes`/`sp.fwd` misaligned with `ownPathOf(l.runRows)` on owed and partly-built lines, and the `HOLD_MS` release window on slow big-save `sendTrips` remains; held by T-6974.
   - goals: none further away (once `drawnRow` is replaced so partly-built lines are not broken; as written, `drawnRow` would regress L3/L4 on partly-built lines).

**250 ms `HOLD_MS` cap on big saves:**
- Yes, it leaves a window — specifically a **mixed-version** window (new network tables drawn with old trips), not merely the old consistent drawing staying up longer.
- While a non-`noTrips` state is held in `this.held` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L232), [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1090-L1095)), the old consistent drawing stays on screen for up to 250 ms. If `{ kind: "trips" }` has not arrived after 250 ms, `this.release()` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L872-L877)) applies the **new** network tables while the renderer still has the **old** trips.
- For non-service edits (including stop clicks), `boardAt` is `undefined` ([clockFollowUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUp.ts#L102)), so `loadsLater(undefined)` returns `false` ([clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L124-L131)) and `sendTrips` runs with `withBoard = true`: `trips`, `baysKept`, `boarding_hour_kept`, and `shapeHour` all run synchronously before `{ kind: "trips" }` is posted ([clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L291-L307)). Whenever that exceeds 250 ms on a big save, `HOLD_MS` releases early and draws old trips on the new network until `trips` lands.

CHECK: FAIL
