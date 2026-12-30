VERDICT: simplest

1. **Simplicity & rule:** Sparse `Network::line_lost` (only cut lines), reusing `LWT1` (no new save level, no old-save fallback), existing `line_row_held`/`line_row_limits_rest` limits, and existing schedule edit ops via `setRowBack` is the simplest model.
   - rule: A schedule box always shows what runs, turns red when the track can't fit more, and if full track lowered it, remembers your old number with a clock button to set it back once there is room; exceptions:
     - Typing a number that doesn't fit goes red and is not remembered — **keep** (player sees the limit immediately; remembering an impossible ask leaves a stale target).
     - A cut weekend percent turns into hand-set numbers and remembers the old percent with one button beside the percent box — **keep** (otherwise raising weekdays later silently leaves weekends behind).
     - Switching headway/trains, changing period count, switching to exact timetables, or copying a line clears/drops the memory — **keep** (units/slots changed or it's a new line).

2. **Edit time:** edit time ok
   - Limits for the red number and the clock button add **zero new work per edit**: [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L603) and [SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L378-L382) already query `lineHeld` (`line_row_held`, `line_row_limits_rest`) only while open; closed panels cost nothing.
   - In sim, `snap_once` ([settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L597-L656)) already walks settled lines in scope and writes `line_lost` only on a cut; post-settle clearing is one sparse map lookup per settled line (O(1) skip when empty), and `LineAsk` holds a boxed `Option` (one pointer when empty). `stale_weekend_lines` runs once on load.

3. **Derived state:** derived state: none
   - "At limit" / "has room" is computed on the fly in `rowLimit` ([schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L133-L137)) from the existing `lineHeld` query. `line_lost` is primary player-intent state, not derivable from current rates; `rows.was` is its wire projection.

4. **Visible extras:** visible: Landing 4 adds rows (and raises the red alert badge count) in the Issues list, which Anita's 12-30 words in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L452-L454) did not ask for.
   - Hold Landing 4 for her yes; Landings 1–3 build.
   - When several rows are red (e.g. a full line or a lone line at its terminal's shortest headway), both cells per row turn red via `td.bad` ([style-inspector.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-inspector.css#L62)) — up to 6 cells in the line panel or 20 in the timetable window — and the non-stepper cell ([schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L203), [schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L214-L219)) currently has no `lim.tip` explaining why it is red (see Gaps).

5. **Limits:** limits: ok
   - No fixed speed/memory stop numbers, no track rule rows added/changed, no refusals loosened. The one changed expected result ([t1071_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/t1071_tests.rs#L1237-L1248)) keeps `LWT1` on re-save while keeping what runs identical.

6. **Gaps:** gaps:
   - **Landing 1 — load charging is NOT always nothing (T-8016):** Plan line 55 says *"the builder says in the report what a load charges (expected: nothing)"*. In master, [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L432) calls `a.buy_missing(mode !== "sandbox" && !fresh && saves.loadingInto !== "")` → `fill_fleet` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L258-L276)), which **charges cash** (below zero if short, with the T-8016 notice) whenever `cars_needed` grows past the owned fleet. Mending a weekend headway row charges $0 if weekdays already need ≥ as many trains, **but does charge** if the mended weekend row raises the line's peak fleet above weekdays and spare stock. Weekday service itself is confirmed untouched to the bit ([settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L889-L954), [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L424-L443)). Update line 55 to state this accurately.
   - **Landing 1 — two code guards:**
     - `weekend_places_by` ([net/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/service.rs#L811)) must gate its by-hand headway branch on `self.auto_of(l).is_some()` (matching `weekend_auto` at [net/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/service.rs#L240)), so a count-mode line with leftover `weekend.headways` stays a count.
     - `stale_weekend_lines` ([settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L809-L826)) must keep `on_full(lev) || !kept.contains(...)` (so full-track saves in [t1071_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/t1071_tests.rs#L978-L981) still settle) and filter `!self.svc.lines[l].inactive()` (matching `snap_once` at [settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L598)).
   - **Landing 3 — two missing sync files:** Add [touched.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/touched.rs#L118-L136) (`line_stamp` must hash `self.line_rows_lost(l)`) and [stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L959) (include `rows.was` in the row fingerprint, as in [notes/T-7739.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7739.md#L19)), otherwise a `line_lost`-only change (typing the current running number, or undo clearing memory) won't reach the page.
   - **Landing 2/3 — non-stepper red cell hover:** Either include `lim.tip` (and "Was ...") in the non-stepper red cell's hover ([schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L203), [schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L214-L219)) or apply `.bad` only to the stepper cell.
   - **Landing 3 — save checks, master results, and browser fallback:** Name the specific save check(s) on line 91 (e.g. `checks/t1826-saves.mjs`) and state their result on master. For the non-fixture New York sandbox browser run (line 89), add *"if it doesn't reproduce in 2 runs, stop and report the shape you need"*. (All other master claims — `Icon.history` unused, `scheduling` changelog area, `long_line`/`second_line`/`station_midway`, doc/wiki headings, worker allowlist commands, and budget rows — check out.)

## Goals

- No `{goal:...}` tag in `T-8484`'s head in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L452).
- goals: none further away ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)).

CHECK: PASS WITH FIXES
