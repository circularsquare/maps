### Status on master after T-8454 and T-8461

The fault is **still on master, in a narrower form**:
- **Still broken (same cause in [TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L598-L613)):** Opening a 0-train line still commits `placedFor.current = k` at line 603 on empty `both = [[], []]` with `scale = lo` (24 h), setting `leftT.current = now - 6 h` (before `day0`). When trains arrive, `opens` ([TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L513-L514)) zooms to `openingScale`, but `placedFor.current === k` skips re-placing `leftT.current`, so `xFor` clamps to `0` (`day0`, 1–2 h before `now`).
- **What T-8454 changed:** `TrackApi::schedule_trips` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L777-L784)) now returns `line_trips_stored` (past hours included) for Exact lines. So on master, giving an **Exact** line 288/day no longer leaves 18:00–19:50 empty — it fills 18:00–19:50 with trains, but still leaves the chart scrolled to `day0` (18:00, `scrollLeft === 0`) instead of `now` a quarter of the way in.
- **Where the empty chart still happens on master:** (1) A **Simple** line given its first trains (`schedule_trips` still uses `svc.line_trips` with eras, so 18:00–19:50 is still empty), (2) an **Exact** line given sparse or other-hours trains outside `[day0, day0 + span]`, and (3) any already-running line whose trains all lie outside the default window around `now` (or 6:00 on the other day).
- **What T-8461 changed:** Exact now has two direction count boxes ([SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L331-L357)), not one "288/day" box; typing into one direction populates `cols` for that `dir` (and switching `dir` changes `k`, so the other direction places independently).

---

### Plan check

VERDICT: simplest
1. Reuses the existing `hasOwn` gate (`opens` at [TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L513)) for `placedFor` ([TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L598-L607)) and commits `placedFor` in `zoomAt` ([TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L618-L629)) — ~10 lines in one file, no second model or repair pass.
   rule: The timetable chart opens zoomed to fit the line's trains with now (or 6:00 on the other day) a quarter of the way in, or on the next train if none run in that window, waiting until the line has trains; exceptions: zooming an empty chart first locks the view (keep — without it, adding a train jumps away from where the player zoomed); an already-picked train out of view anchors on that train instead (keep — existing T-4555 rule at [TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L605-L606)).

2. edit time ok
   Pure Preact UI layout in [TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L599-L613) while the schedule panel is open; scans only the open line's `cols` (at most 1,440/day) once on placement.

3. derived state: none
   `hasOwn` is computed inline on render (already computed at [TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L513)); `placedFor` already exists and is simply committed at the same points as `chosen`.

4. visible: as asked; controls: none new
   Matches the task title and goal ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L386-L388)) and the orchestrator's settled call on Step 3 ([T-8444-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8444-plan.md#L16)).

5. limits: ok
   No speed/memory thresholds, no removed penalties or loosened refusals, no track rule rows touched.

6. gaps: stale proof and line numbers after T-8454/T-8461, missing doc file, and `k` scope for `zoomAt`
   - **Stale proof ([T-8444-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8444-plan.md#L12)):** On master, Exact + 288/day on Line 42 is no longer empty at 18:00–19:50 (T-8454), and Exact now has one box per direction (T-8461). Update the proof on `helsinki-day-121` (`artifacts/trainworld/held-saves/saves/trainsworld-helsinki-day-121.save`, exists) to verify: (a) Simple 0 -> trains (was empty 18:00–19:50 on master, now opens at `now`), (b) Exact 0 -> 288 in the shown direction's box (was stuck at `day0` 18:00 on master, now opens with `now` a quarter of the way in), (c) a line with trains only outside the `now` window (exercises Step 3), and (d) an already-running line still opens with `now` a quarter of the way in.
   - **Stale line numbers in [T-8444-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8444-plan.md#L3-L10):** `507–509` -> `508–514` (`opens` is line 513), `586–596` -> `598–613` (`leftT.current` is line 606), `zoomAt` `606–617` -> `618–629`.
   - **Hoist `k`:** `k` is currently local to `useLayoutEffect` ([TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L600)); hoist it so `zoomAt` ([TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L618-L629)) can commit `placedFor.current = k`.
   - **Missing doc in Production files:** Update [ui-windows.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-windows.md#L681) ("opening with now a quarter of the way in") to note waiting for the first own trains and opening on the next train when the default window has none, and add `trainworld/docs/ui-windows.md` to Production files.
   - **Verified clean:** `Budget: logic` matches `CLAUDE.md:119`; no other callers or tests break; no standing game checks run.

### Goals

- T-8444 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L386).
- goals: none further away

CHECK: PASS WITH FIXES
