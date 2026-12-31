## T-8495 ([T-8495-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8495-plan.md))

1.
VERDICT: simplest
- Reads the generated `TRACK_SPECS` ([trackSpecs.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trackSpecs.ts#L3-L31)) and the line's stored type via `modeOf(st)` ([vehicle.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/vehicle.ts#L23-L24)), with no Rust/WASM changes and no second model or old-save fallback.
- rule: Once a line has a stop, only stations and track its trains can run on show markers and can be clicked (trains on regular and high-speed track, trams also on tram track, other rail kinds only on their own); exceptions: the line's own existing stops always show (keep — without it, an odd stop on an old broken mixed-kind line could not be clicked off).

2. edit time ok
- `applyKinds` runs once per world/tiers update beside the existing station loop ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L444-L459)), never on hover or in `place()`, and leaves fewer shown markers for `place()` and `hit()` on big saves.
- `trackPoint` ([lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L155-L184)) uses `edgesNear` ([snapIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/snapIndex.ts#L332-L334)). Minor correction to the plan's Cost note: the second `trackPoint` check also runs on empty map while an Exact "+ Waypoint" row is armed (`row?.kind === "waypoint"`, [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L73)), not only with Shift held, but it stays bounded to nearby edges.

3. derived state: none
- `otherKind` is overlaid on the existing `this.tiers` map at its two existing write points ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L448-L456)) and cleared from carry-over on world change. `runsOn` computes from `TRACK_SPECS` (single source generated from `params.rs`).

4. visible: as asked
- Matches Anita's 12-30 ask, the orchestrator's settled train-first call, and the stops/waypoints parity rule in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L98-L99).

5. limits: ok
- No fixed speed/memory numbers, no removed limits/penalties, and no track rule row edits (R109 and R26 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L69) and [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L122) stay unchanged).

6. gaps: four small fixes needed before/during build
- **Paths checked**:
  - Station marker & platform circles: hidden via `HIDDEN_TIERS` in `place()` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L913)) and `NO_CLICK_TIERS` in `buttonsFor` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L503)), so omitted from `hit()`.
  - Click / Shift-click on the station as drawn, and Exact "+ Stop" row (`stopRowAdd`): all go through `aimAt` -> `onStation()` -> `stops.isRefused(mark.id)` ([lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L81-L83)) -> `activate` refuses with `noStopText`.
  - Right-click & touch long-press on marker: use `this.pick` -> `this.hit` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L352), [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1627)), so hidden stations are ignored.
  - Search ([Search.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Search.tsx#L62-L67)): only moves the camera when a tool is active, never adds a stop.
  - Keyboard `G` (`addAllPassedSelected`, [lineActions.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineActions.ts#L224-L244)): only adds `st.passed` stations already on the line's routed path.
  - Real networks / multi-kind complexes: each station node has one `node_kind` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L105-L114)), no station sits where tram and rail meet ([track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L551-L553)), and each node gets its own `StationInput` and marker ([clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L426)), so a tram stop beside a train station hides alone (resolves the plan's `[G]`).
  - Hand-switched train types: all four `TrainType::PICKS` ([params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L1104)) map to `joinGroup: 0, family: 0`, so switching never changes what is offered.
  - Old broken mixed-kind saves: `applyKinds` skips `this.line.stops`, so odd stops stay removable; once removed, `modeOf(st)` updates and markers follow.
- **Fixes to apply**:
  1. Call `applyKinds()` **after** `applyGuesses()` at [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L448) and [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L456); otherwise removing an odd stop from a broken mixed line flashes `"route"` until `markerTiers` arrives (because `settleClick` at [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L868-L869) returns early when `isStop === shownStop`).
  2. Type `modeTrack(mode)` in [trackKinds.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trackKinds.ts#L28-L40) to return `TrackSpec | undefined` or exclude `"ferry"` (which has no row in `TRACK_TYPES`).
  3. Touch Waypoint button (`viaTap` in [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L101-L110)): tapping incompatible track currently falls back to `toolNotes.viaTap` instead of `stopMarkers.otherTrack`; add the same wrong-track check as `aimAt`'s `waypoint`.
  4. Name the docs heading `trackKinds.test.ts`'s top comment will cite (e.g. `docs/ui-building.md` / `docs/track-and-service.md`), and use the full worker-allowed changelog command (`venv\Scripts\python.exe trainworld/tools/changelog.py add ... --area track --task T-8495 --by <tree>`; area `track` verified in [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L60)).

- Goals: no goal tag on T-8495 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L172-L174)). `goals: none further away` (line-stop filtering is neither drawing track nor placing a station, so Track 4 and Track 9 are untouched; Saves 1 is preserved).

CHECK: PASS WITH FIXES

---

## T-8496 ([T-8496-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8496-plan.md))

1.
VERDICT: simplest
- Four lines in `Board` ([SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L112-L117)): store `picked: string | null`, derive the default from `st.daily` ([types.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/types.ts#L396-L397)) and `l.stops`, avoiding a jump and a wasted worker query on open.
- rule: Until you pick a station, an Exact line's schedule window opens on its first stop that isn't an end of the line; a line with none, and any Simple line, opens on its first stop; exceptions: none.

2. edit time ok
- UI-only render expression over `stops` in `Board`; zero edit-time or hover-time work.

3. derived state: none
- Only the player's explicit pick is stored (`null` initially); the shown station is computed on render from `st.daily`, `stops`, and `l.stops`.

4. visible: as asked
- Matches Anita's 12-30 yes (`a-2026-12-30-37`, [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L442-L444)).

5. limits: ok
- No fixed limits, removed checks, or track rule changes.

6. gaps: none
- Verified all callers of `Board` (`LineBody` at [SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L402) and `BusBody` at [SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L440), both keyed by `l.num`), `st.daily` population ([clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L579)), `LineSvc::stop_times` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L735-L739)), doc/wiki targets ([ui-windows.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-windows.md#L655), [scheduling.md](file:///C:/Users/anita/projects/maps/trainworld/wiki/scheduling.md#L23)), and that T-8314 is still unreleased in [next.json](file:///C:/Users/anita/projects/maps/trainworld/changelog/next.json#L241). Budget matches the UI row.

- Goals: no goal tag on T-8496 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L442-L444)). `goals: none further away`.

CHECK: PASS
