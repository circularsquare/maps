VERDICT: simplest
The normal box holds a fixed screen-pixel width from zoom 15 to 14 (`BOX_WIDTH_ZOOM` in [stationGeometry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationGeometry.ts#L26)), while a side facing a bare track must stay clamped to half the gap, so an outer-track box is necessarily asymmetric on screen. Replacing 1-bit `hemmed`/`ST_HEMMED` with 2-bit `open`/`ST_OPEN_NEG`/`ST_OPEN_POS`, computing `openReachPx` in one owner (`boxSidePx` + `BOX_HW_GLSL`), and baking the centre shift into `StationShape.pts` and `STATION_VS`'s `cs - across * shift` keeps picking, selection outlines, annexes, and bubble cut-outs aligned with no per-caller repair.

2. edit time ok
No scans, caches, or whole-save work are added; [networkStations.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkStations.ts#L460) compares `.open` in place of `.hemmed` per dirty station, and the shaders add one `cosh` and a few float ops per station vertex.

3. derived state: none
`PlatformSpan.open` is computed in `spanForRun` ([stationGeometry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationGeometry.ts#L289-L300)) from the same `bySlot` and `face` inputs that produced `hemmed`; `StationStyle.halfPitchPx` is computed per frame alongside `boxLinePx`/`boxRingPx`.

4. visible: one-platform stations on an open side lose 0.7 m of bulge depth (<0.5 px at zoom 15) because their open-side ground rim becomes 4 m instead of 6.8 m; outer platforms of wide all-platform stations also widen to match normal side platforms, which follows the task goal.
Plan "What the player will see" ([T-6648-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6648-plan.md#L93-L100)) notes both explicitly.

4b. limits: ok
No fixed speed or memory stop rules. Replacing the `hemmed` assertions in [stationWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationWidth.test.ts#L57-L92) and [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L619) preserves what they held up: closed sides never reach bare tracks, facing one-boxes on `[6, -6]` still touch, and both-open spans stay at least normal width.

5. gaps: three fixes needed in the plan before building:
- **`boxKind` drops `ST_SPAN`, conflating plain boxes and middle-track hemmed spans:** [T-6648-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6648-plan.md#L40) specifies `boxKind(flag, perM)` returning `{ tram, open, perM }`, but both a plain box (`ST_SPAN` off) and a middle-track hemmed span (`ST_SPAN` on, e.g. slot 1 of 3 tracks) have `open === 0`. Include `span: (flag & ST_SPAN) !== 0` (or pass `flags` directly) so `stationShape` ([stationGeometry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationGeometry.ts#L539-L549)) gives plain boxes the normal floor and closed spans the `rim + 1 px` floor.
- **`ghostShape` drops `tram`:** [T-6648-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6648-plan.md#L57) passes `boxKind(spanFlags(span), perM)` in [stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L399), omitting `| (tram ? ST_TRAM : 0)`; master passes `{ tram, hemmed: !!span?.hemmed }`, so tram ghosts would lose `TRAM_BOX` (0.7x) width.
- **`StationStyle.halfPitchPx` uses device px (`0.5 * G`) and is skipped on an empty map:** in [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L493), `G = lanes.gap * dpr` is in device px while `StationStyle` fields are CSS px (cf. `:789-790`), and setting it beside `su.u_fixed` inside `if ((n.stationCount || rnd.standCount || rnd.movePlanStCount) && !stationsOff)` (`:466`) leaves `halfPitchPx` `undefined` when placing the first station on an empty map. Set `halfPitchPx: 0.5 * lanes.gap` unconditionally in `prepare` (`:73`, or at `:167` where `lanes = laneState(zoom)` is already computed).
- Minor note for the builder: [stationWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationWidth.test.ts#L23-L26) extracts `BOX_HW_GLSL` from its first `{` to its last `}`, so keep `kAt(y)` outside `BOX_HW_GLSL` (or update the test's extractor to target `boxSidePx` only).
- All other readers, deletes, done command, and fixture (`trainsworld-berlin-day-2.save`) check out; no pricing paths are touched.

6. No `{goal:...}` tag on T-6648 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L621)).
goals: none further away

CHECK: PASS WITH FIXES
