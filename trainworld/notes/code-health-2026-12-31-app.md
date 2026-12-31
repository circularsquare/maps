# App-side code health (reading only)

Overall, the app side (`ui/`, `game/`, `map/`) is in good shape: mode tables (`game/modes.ts`, `game/trainTypes.ts`, `game/vehicle.ts`) are well unified, and no code guesses a mode from size, speed, or capacity. Five concrete duplications remain — none overlap files held by running work, and none repeat `TASKS.md` or earlier reviews.

## Findings

### 1. City, Country, and All cities count lines by two different rules (Category 2)
- **Where:** [CityDetails.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/CityDetails.tsx#L35-L42) (`cityScope`, called at [L55](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/CityDetails.tsx#L55) and [L109](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/CityDetails.tsx#L109)) vs [AllCitiesView.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/AllCitiesView.tsx#L24-L25) and [CountryView.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/CountryView.tsx#L35-L38). Also [AllCitiesView.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/AllCitiesView.tsx#L35-L64) / [CountryView.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/CountryView.tsx#L49-L69) duplicate the 7-row summary list, and [CityDetails.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/CityDetails.tsx#L145) & [L155](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/CityDetails.tsx#L155) hand-roll the boardings header instead of `<BoardingsHeader />` ([widgets.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/widgets.tsx#L63-L67)).
- **Disagreement:** `cityScope` scans `stationsById(w)` (rail/tram/port/BRT only, excluding street bus stops, with no `s.built` check) using `linesAtMap(w)` (both runs). `AllCitiesView` and `CountryView` scan `stopsById(w)` (including street bus stops) with `st.built`, but check `l.stops` only (missing return-run `backStops`).
- **Player sees:** A bus-only city shows **Lines: 0** in City view, **Lines: N** in Country/All cities, and Country view's own Top lines section vanishes (`scope.length === 0`) right under `Lines: N`. A blueprint-only rail line counts in City view but not Country/All cities; a return-run-only stop counts in City view only.
- **One owner:** One `cityScope(ids, stopsById(w), w)` filtering `s.built` via `linesAtMap(w)` in `CityDetails.tsx`, shared by all three views; share the 7-row summary and use `<BoardingsHeader />`.
- **Lines:** ~60 removed, ~25 added. **Risk:** Verify `PlacesNetwork` handles street-bus-only stops in `purposeScope`/`lineRows` (already keyed by stop id). **Player change:** Yes (consistent line counts and bus-only top lines; hover tooltip added to City/Country boardings headers). **Check:** `npm run check` + 1 screenshot on a city with bus lines.

### 2. Track speed-limit clamping disagrees on ground street-tram pieces (Category 2)
- **Where:** [pieceAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pieceAhead.ts#L24-L29) (`keptLimit`) vs [PieceLimit.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/PieceLimit.tsx#L19-L25) (`kindTop` / `kept`).
- **Disagreement:** Sim's `piece_limit` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L242-L246)) and `pieceAhead.ts` keep limits up to `TRACK_SPECS.tram.vCapKmh` (75 km/h) on any street-tram piece. `PieceLimit.tsx:25` clamps against `kindTop(e)` (60 km/h at grade), dropping 60–70 to `0`.
- **Player sees:** Stepping a mixed selection containing a ground street-tram piece to 60 or 70 km/h leaves `usePieceLimit`'s `settled` check ([PieceLimit.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/PieceLimit.tsx#L38)) permanently false (`e.limit` is 60/70, `shown` is 0), freezing the local `asked` state until deselection.
- **One owner:** Export `keptLimit(e, kmh)` from [pieceLimit.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pieceLimit.ts#L1-L25) and call it from both `pieceAhead.ts` and `PieceLimit.tsx`.
- **Lines:** ~12 removed, ~8 added. **Risk:** Low; keep `kindTop` for display/stepping while using `keptLimit` for stored-limit comparison. **Player change:** Yes (fixes stuck stepper state on mixed street-tram picks). **Check:** `npm run check` + unit test in `pieceLimit` (existing pure module).

### 3. Hand-rolled modals and typed-value inputs duplicate `Modal` and `TypedValue` (Category 1)
- **Where:** Three `<dialog class="saves-panel">` copies — [AdvancedFares.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/AdvancedFares.tsx#L223-L238), [SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L466-L480), [CrowdingPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/CrowdingPanel.tsx#L905-L942) — vs [Modal.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Modal.tsx#L51-L69). Two typed-input copies — `HoursBox` ([schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L567-L605)) and `LevelStepper` ([widgets.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/widgets.tsx#L338-L393)) — vs `TypedValue` ([widgets.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/widgets.tsx#L164-L194)). (Minor sibling: `Friends.tsx:14-25` hand-rolls `<dialog class="confirmation">` instead of `ask`.)
- **Disagreement:** `SchedulePanel` and `CrowdingPanel` skip `composing(e)` on Escape; `HoursBox` omits `e.stopPropagation()` on Escape ([schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L601)), so pressing Escape while editing row hours closes the entire Schedule panel.
- **One owner:** Extend `Modal` with optional `label`, `headCls`, `onEscape`, `onKeyDown` and `title: ComponentChildren`; use `TypedValue` (adding optional raw-string commit/class) in `HoursBox` and `LevelStepper`.
- **Lines:** ~115 removed, ~35 added. **Risk:** Keep `undoKeys` and `pickedTrain` Escape priority in `SchedulePanel`/`AdvancedFares` via `onEscape`/`onKeyDown`. **Player change:** Yes (Escape in `HoursBox` cancels editing instead of closing Schedule; IME-safe Escape in Schedule/Crowding). **Check:** `npm run check` + 1 screenshot of Schedule/Crowding/Fares modal.

### 4. Track count stored in three writable signals kept in sync by hand (Category 3)
- **Where:** [game/ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L752-L815) (`quadTrack`, `singleTrack`, `countPicked` all writable, manually synced in `setQuadTrack`, `setSingleTrack`, `setDoubleTrack`, `setTrackType`).
- **One owner:** Keep `countPicked` (`1 | 2 | 4`) + `moreTracks` as the only writable state; derive `singleTrack` and `quadTrack` as `computed(() => !trackSettings.value.plain && countPicked.value === 1|4)`. Update the one direct writer in [pointerWork.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pointerWork.test.ts#L274-L290) to `setSingleTrack(...)`.
- **Lines:** ~30 removed, ~12 added. **Risk:** Low; all production callers already read `.value`/`.peek()` and write via `setSingleTrack`/`setQuadTrack`/`setDoubleTrack`/`setTrackCount`. **Player change:** None. **Check:** `npm run check` + `pointerWork.test.ts`.

### 5. Top bar transit-mode breakdown includes inactive cities; list inline-rename copied 3×; dead `ALL_CITIES` export (Categories 2, 1, 4)
- **Where:**
  - (a) [TopBar.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TopBar.tsx#L379) passes `builtCities().keys()` (includes inactive cities) to `citiesTransit(...)`, while [worldTotals.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/worldTotals.ts#L87) uses `activeBuiltOf(world.value)`. One owner: return `ids` (or `transit`) from `worldTotals()`.
  - (b) Three identical `<input class="name-edit grow">` inline-rename blocks in [LinesTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx#L433-L435), [LinesTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx#L824-L826), and [StationsTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StationsTab.tsx#L149-L152) lacking `NameEdit.tsx`'s `done` ref guard on Escape. One owner: small `ListNameEdit` helper in [listParts.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/listParts.tsx).
  - (c) Dead export `ALL_CITIES` in [Cities.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Cities.tsx#L105). Proof: `git grep -n "ALL_CITIES" trainworld/app/src` returns only `Cities.tsx:105` and an unrelated local `const ALL_CITIES` in `Community.tsx:365,389`.
- **Lines:** ~35 removed, ~20 added. **Risk:** Low. **Player change:** Minor (World transit-mode bar matches active cities; Escape during list rename reliably cancels). **Check:** `npm run check` + `worldTotals.test.ts` + 1 screenshot.

## Tasks (best first; zero file overlap between tasks, zero overlap with running work)

1. **City, Country, and All cities count lines by one shared rule**
   - *Context:* `CityDetails.tsx` `cityScope` scans unbuilt-inclusive `stationsById` (missing street bus stops) across both runs, while `AllCitiesView.tsx` and `CountryView.tsx` scan built `stopsById` on `l.stops` only. On bus-only cities, Country/All cities show `Lines: N` while City view shows `0` and Country's Top lines disappears. `AllCitiesView` and `CountryView` also duplicate the 7-row summary, and `CityDetails` omits `<BoardingsHeader />`.
   - *Goal:* Share one built-stops both-runs `cityScope` and summary block across City, Country, and All cities, and use `<BoardingsHeader />` in `CityDetails`.
   - *Files:* `trainworld/app/src/ui/inspector/CityDetails.tsx`, `trainworld/app/src/ui/inspector/AllCitiesView.tsx`, `trainworld/app/src/ui/inspector/CountryView.tsx`
   - *Effort:* 30 min. *Overlap:* None.

2. **Speed-limit clamping uses one rule for preview and selection bar**
   - *Context:* `game/pieceAhead.ts` `keptLimit` matches the sim's `piece_limit` (street-tram keeps limits up to 75 km/h), while `ui/inspector/PieceLimit.tsx` `kept` clamps to `kindTop` (60 km/h at grade). Stepping a mixed pick with ground street-tram to 60–70 km/h leaves `usePieceLimit` unsettled.
   - *Goal:* Move `keptLimit` into `game/pieceLimit.ts` and call it from both `pieceAhead.ts` and `PieceLimit.tsx`, with a unit test for street-tram limits.
   - *Files:* `trainworld/app/src/game/pieceLimit.ts`, `trainworld/app/src/game/pieceAhead.ts`, `trainworld/app/src/ui/inspector/PieceLimit.tsx`
   - *Effort:* 20 min. *Overlap:* None.

3. **Fares, Schedule, and Crowding dialogs use `Modal`; `HoursBox` and `LevelStepper` use `TypedValue`**
   - *Context:* `AdvancedFares.tsx`, `SchedulePanel.tsx`, and `CrowdingPanel.tsx` hand-roll `<dialog class="saves-panel">` instead of `Modal.tsx` (dropping IME `composing(e)` checks on Escape). `schedule.tsx` `HoursBox` and `widgets.tsx` `LevelStepper` hand-roll `TypedValue`, and `HoursBox` omits `stopPropagation()` on Escape, closing the Schedule dialog when cancelling an edit.
   - *Goal:* Extend `Modal` and `TypedValue` with the needed optional hooks and replace all five hand-rolled copies.
   - *Files:* `trainworld/app/src/ui/Modal.tsx`, `trainworld/app/src/ui/AdvancedFares.tsx`, `trainworld/app/src/ui/inspector/SchedulePanel.tsx`, `trainworld/app/src/ui/inspector/CrowdingPanel.tsx`, `trainworld/app/src/ui/widgets.tsx`, `trainworld/app/src/ui/inspector/schedule.tsx`
   - *Effort:* 40 min. *Overlap:* None.

4. **Track count is stored once in `game/ui.ts` with `singleTrack` and `quadTrack` computed**
   - *Context:* `quadTrack`, `singleTrack`, and `countPicked` are three writable signals manually synced across four setters in `game/ui.ts`. Only `map/pointerWork.test.ts` writes `singleTrack.value` directly.
   - *Goal:* Derive `singleTrack` and `quadTrack` as `computed()` from `countPicked` and `trackSettings`, and switch `pointerWork.test.ts` to `setSingleTrack`.
   - *Files:* `trainworld/app/src/game/ui.ts`, `trainworld/app/src/map/pointerWork.test.ts`
   - *Effort:* 15 min. *Overlap:* None.

5. **World transit breakdown excludes inactive cities; list inline-rename shared; dead `ALL_CITIES` removed**
   - *Context:* `TopBar.tsx:379` passes `builtCities()` instead of `activeBuiltOf` to `citiesTransit`; `LinesTab.tsx` and `StationsTab.tsx` duplicate inline rename inputs three times without an Escape blur guard; `Cities.tsx:105` exports unused `ALL_CITIES`.
   - *Goal:* Use `worldTotals()`'s active cities for the World transit-mode breakdown, extract a guarded `ListNameEdit` in `listParts.tsx`, and delete dead `ALL_CITIES`.
   - *Files:* `trainworld/app/src/ui/TopBar.tsx`, `trainworld/app/src/game/worldTotals.ts`, `trainworld/app/src/ui/Cities.tsx`, `trainworld/app/src/ui/LinesTab.tsx`, `trainworld/app/src/ui/StationsTab.tsx`, `trainworld/app/src/ui/listParts.tsx`
   - *Effort:* 25 min. *Overlap:* None.
