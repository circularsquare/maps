VERDICT: simplest
One `ModeIcons` component and `trackTypeIcons()` table in [widgets.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/widgets.tsx) covers station kinds, track bar types (desktop and phone), and selection bar types; dropping `tracks.length >= 2` in [TrackPicture.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TrackPicture.tsx#L73) reuses the existing `+` control for single track; Enable/Disable becomes one button matching `togglePicked` in [blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L517). Keeping sim `edgesTracks`/rebuild `tracks` avoids churning Rust tests and `edit_bench` fixtures.

2. edit time ok
Drops the bar-level `useAddTrack(addPieces, 0)` query in [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L257); single-track places now issue the same two `useAddTrack` side queries as doubles ([TrackPicture.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TrackPicture.tsx#L75-L76)). No whole-world scans added.

3. derived state: none
Removes `addTrackRed` ([blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L312)), `addHover` ([Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L254)), `rebuildTracks` ([rebuild.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/rebuild.ts#L27)), and unused `pickedState` count fields; adds no derived state.

4. visible: with Advanced open, the track bar's four settings wrap into a 2-column grid (one line taller, trading against "without adding more lines of height", flagged in the plan as a question for her); single-track picks also gain `+` buttons on `TrackPicture` so "we can just add it on the red/blue lines thing" works on single track.

4b. limits: ok
No fixed speed/memory stop rules, no removed penalties or test limits, and 0 track-rule rows added or reworded.

5. gaps: four caller/selector misses:
- `see.blueprintBar().length` in [reads.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/reads.mjs#L123) queries `:scope > .num`; wrapping children in two `div.bp-row` elements breaks it (needs `.num` or `.bp-row > .num`).
- `makeTracks` in [actions.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/actions.mjs#L433-L447) (and its callers/exports in [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L31), [session.mjs](file:///C:/Users/anita/projects/maps/trainworld/mcp/session.mjs#L539-L542), [tools.mjs](file:///C:/Users/anita/projects/maps/trainworld/mcp/tools.mjs#L257)) clicks `Single track`/`Double track` inside `.blueprint-bar`, which are being deleted; also `addTrack` in [session.mjs](file:///C:/Users/anita/projects/maps/trainworld/mcp/session.mjs#L529-L532) / [tools.mjs](file:///C:/Users/anita/projects/maps/trainworld/mcp/tools.mjs#L230) defaults `side = null`, which hits the deleted button branch of [actions.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/actions.mjs#L391-L401). Update or remove these.
- Phone CSS in [style-screens.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-screens.css#L366) has `.blueprint-bar > * { flex: none; }`, which won't match children inside `display: contents` `.bp-row` wrappers (needs `.blueprint-bar .bp-row > * { flex: none; }`, matching `.tool-bar .tb-row > *` at [style-screens.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-screens.css#L334)).
- `toolbar().type` in [reads.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/reads.mjs#L67) excludes `.tb-kind`; when `TrackBar` switches to `ModeIcons`, scope the selector to `.track-bar` (or a distinct class) so it reads `aria-label` without matching `StationBar`'s `.tb-kind`.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L748-L751) lists no goal tag for T-7067, and no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true (no new refusals, track/routing changes, or perf regressions).

CHECK: PASS WITH FIXES
