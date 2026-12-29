VERDICT: simplest

1. Simplest model: keeping the old service's phases, `profile_meta`, and already-cached run samples while owed is simpler than holding back the path-first state or zeroing and re-laying out phase tables twice per stop edit. `svc_trains(l) = svc_any(l).filter(|s| s.ok)` in [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L982-L989) aligns `push_phases`, `stamp_phases`, and `meta_rows_of` with `lines_info` ([snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L396-L398)) and `trips`, with no second model or fallback.
   rule: After a stop edit, a line's trains keep running on their previous path and timetable until the new timetable is ready, then switch together; exceptions: none.

2. edit time ok
   - `checkSamples` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L281-L309)) skips work while `a.owes()`; `svc_trains` skips `LineSvc::stale` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L379-L381)); and keeping the same `line_phase_stamp` avoids re-reading and re-laying out `StatePhases.allBuf` ([stateRowsPhases.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsPhases.ts#L101-L115)) during the owed state. Step 3 does only O(1) map lookups.

3. derived state: none
   - No new derived cache is added; the plan keeps existing `Kept.meta_rows`, `StatePhases`, `lineMerc`/`lineBends`, and `backDrawn` aligned with `trips` while owed. (`Kept::lines_moved` already tracks `line_broken` in [kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L262-L269), and `refresh` tracks `line_ok` at [kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L632), so `kept_check` stays in sync.)

4. visible: as asked
   - Trains stay drawn on their old path and times during the ~2 s stop-edit settle instead of vanishing.

5. limits: ok
   - No fixed speed/memory stop rule, no loosened refusal or penalty, no track rule rows changed. The one expected-result change in [kept_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept_tests.rs#L217) (`line_phase_stamp(l0)` staying equal to `l0_stamp_before` instead of `empty_stamp` while owed) is explicitly listed in the plan for approval.

6. gaps:
   - **Can what is kept outlive its edit? Yes, for `backDrawn` (fix in Step 3):** `backDrawn` is never deleted in `tablesForRuns` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L601-L622)) when `l.runRows` is present with `back.length === 0`, and `spliceBack` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L236-L243)) can store `{ key: "", ... }` if a line becomes symmetric on a tiny cut. On a later stop edit while owed (`l.runRows` missing), Step 3's fallback would revive that old `backDrawn`. Fix: delete `backDrawn.delete(l.id)` when `l.runRows && !l.runRows.back.length` (and return `false` in `spliceBack` when `key === ""`), and gate the `backDrawn` fallback explicitly on `a.owes() && !l.runRows`.
   - **Second quick click loses `backDrawn` (fix in Step 3):** if click 2 arrives after `settle: services` rebuilt `L` and `forget()` runs `dropBack(L)` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L179-L214)), `backDrawn` is empty and the old return run is in `droppedBack`. Step 3 restores `dropped` in `firstRun`, but does not restore `droppedBack` in `tablesForRuns` (with `drift > DRIFT_MAX_M` so settle resamples it whole).
   - **Is keeping old times and paths right for every edit named?** Yes for all settled/single-click edits in the table (note: `set_line_one_way` in [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L797-L802) settles immediately rather than owing trains, and broken/removed lines return `None` from `svc_any`). One narrow caveat on two quick clicks: if click 2 arrives *after* `settle: services` ([clockFollowUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUp.ts#L135)) replaced `svc.lines[L]` with post-click-1 service `S1` and before `settleOwed()` ran `forget()`, `svc_trains` serves `S1`'s times/length while `dropped` holds pre-click-1 path `M0` until click 2 settles (at most ~1–2 s; cannot outlive settle because `L` is stale so `note_moved` in [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L1144-L1162) always marks it moved and `drift > DRIFT_MAX_M` forces a whole resample).
   - **Commands & budget:** all five commands in the plan are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L273-L309) and match the Edit speed budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L120), except "The run" asks for two `player-big.save` game runs (before on master + after in tree) rather than one; note that the Rust code already proves the before-state (`svc_geom` -> 0 phases), so only the after-run is strictly needed if time is tight.

## Goals
- No goal id in T-8348's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L481)).
- goals: none further away

CHECK: PASS WITH FIXES
