# T-6265 plan: one distance helper and one hex parser in the app

**Plan check (notes/T-6265-check.md): PASS WITH FIXES.** Its gaps list is part of this plan: apply each item (extra readers, files, deletes and done-command fixes) as if written here; where it corrects a file or function name, the check wins.

Written against master 3fab14956 from the Fable survey (artifacts/trainworld/claude-reviews/refactor-survey-2026-12-12.md #3 and #7). Paths are under `trainworld/app/src/`. Nothing here was run.

## The survey's claims, checked
- Flat copies at game/busLinks.ts:21, :32, :108, :381; colourPick.ts:65-71; lineActions.ts:64-69; blueprintPick.ts:298; bridge.ts:454; map/busStops.ts:52; streetSnap.ts:209; basemap.ts:309: right. **Corrections:** busLinks.ts:20 is already a named helper, `groundM(a, b)`, read at :47, :114, :234, :294, :329, :403, :414 and ui/inspector/BusStopInspector.tsx:32; and **map/geo.ts:77 is also called `groundM`** but is great-circle: two formulas under one name. There are three flat variants today: 111,320 at the first point's latitude (busLinks), 111,320 at the mid latitude (blueprintPick), and `EARTH_R` (111,195 a degree) at the mid latitude (game/walks.ts:154 `metresBetween`, about 20 readers).
- M_PER_DEG redeclared at game/terrainBlocks.ts:7 and map/stationTool.ts:85, and workers/realRoute.worker.ts:66 holds 111,195 under that name: right. Also missed: `EARTH_R` redeclared at workers/lineProfile.ts:21, diagram/sheet.ts:274, diagram/waterReal.ts:47, ferry/route.ts:104 (`R_EARTH`); `111320` literal at diagram/cut.ts:187, diagram/sheet.ts:243.
- Great circle: game/zoneLengths.ts:53-56 (`km`, haversine on 6371.0088), game/marketRule.ts:63 redeclares EARTH_R: right. Leave the chord at marketRule.ts:589-590, and `placeKm` (:231) with it, so the two keep agreeing.
- Hex: palette.ts:297 `rgb`; copies at diagram/shared.ts:31, map/basemap.ts:36 and :622, map/faceTones.ts:70, ui/thumbShade.ts:14; hex to int at workers/clockEdits.ts:41 (`colourInt`), workers/clockWordLines.ts:28, map/lineToolAhead.ts:93; int to hex at workers/clockMain.ts:47 and workers/stateRowsParts.ts:332: right. Also missed: basemap.ts:35-38 and faceTones.ts:72-74 are the same `mix(a, b, t)`.
- palette.ts imports only `@preact/signals` and touches no DOM; workers/commuters.worker.ts:10 already imports it. Worker-safe: confirmed.

## Simplest model and invariant
- **Invariant:** a distance between two lng/lat points is `metresBetween` (flat) or `greatCircleM`, both in game/frame.ts beside `EARTH_R` and `M_PER_DEG`; a `#rrggbb` string is parsed and written only by game/palette.ts.
- **One flat formula:** `metresBetween`'s (mid latitude, `EARTH_R`), moved to frame.ts with its name kept. It is symmetric, so busLinks.ts:114's `Math.min(groundM(a, b), groundM(b, a))` becomes one call. busLinks' `groundM` goes; its readers call `metresBetween`.
- The cost: sites on the 111,320 form move by up to 0.11% (0.1 m at a 100 m reach). These are panel thresholds and labels only (bus places, the "beside" colour test, the next free colour, pick and snap reaches, the agent bridge's `distanceM`); no demand input reads them.
- **Great circle:** geo.ts `groundM` moves to frame.ts as `greatCircleM`; zoneLengths' `km` calls it over 1000.
- **Constants:** every redeclared `EARTH_R` and every 111,320 literal imports frame.ts's (same value, same bits). realRoute.worker.ts:66 is renamed `M_PER_DEG_SPHERE` there (value kept). Grid and cell scales (`kx`, `ky`) stay: they are not pair distances.
- **Hex:** palette.ts gains `hexInt(hex)`, `hexOf(int)` and `mixHex(a, b, t)` beside `rgb`.
- Left alone: diagram/regions.ts:21 `KM_PER_DEG = 111.195` and game/countryNear.ts:48 (other literal values, changing them shifts bits); diagram/view.ts:187 `lightness` (takes #rgb and rgb() too).

## Readers, from a search
- metresBetween: listScope.ts:56, transitModes.ts:128, walks.ts:202, map/busDraw.ts:635, :1241, :1366, ferryDraw.ts:115, :439, :453, stationPort.ts:37, stationTool.ts:155, :343, toolMarks.ts:352, tools.ts:444, trackDraw.ts:611, tripView.ts:303
- geo.ts groundM: geo.ts:70, game/fareZonePaint.ts:220
- palette `rgb`: colourPick.ts:3, map/buildingFloors.ts:18, busLayer.ts:33, intercityView.ts:39, logoNetwork.ts:12, networkLines.ts:6, rendererShaders.ts:8, trackTagRows.ts:12, ui/inspector/MareyChart.tsx:18
- clockMain `hex`: clockSaveOpen.ts:22; stateRowsParts `hex`: its own :295

## Deletes
- busLinks.ts `groundM`; geo.ts `groundM`; zoneLengths.ts `km` body; walks.ts `metresBetween` (moved)
- local `rgbOf`, `hex`, `p`, `rgb`, `colourInt`, `mix` copies listed above; clockMain.ts and stateRowsParts.ts `hex`
- the local `M_PER_DEG` and `EARTH_R` declarations listed above

## What the player will see
Nothing they could tell. A distance label or reach on the 111,320 sites may differ by 0.1% (a "1.00 km" could round differently once in a long while). Colours are the same bits.

## Edit time and derived state
- Edit time ok: one `cos` a call where colourPick and busLinks' grids hoisted one per point; these run on a colour pick or a bus edit, not per frame. No whole-world scan added.
- Derived state: none.

## Production files
- game/frame.ts#metresBetween#greatCircleM; game/walks.ts#metresBetween; map/geo.ts#groundM; game/zoneLengths.ts#km
- game/busLinks.ts#groundM#busStopLinks#CELL#walkApart#buildPlaces#brtJoins#toRoute#routeMeets; ui/inspector/BusStopInspector.tsx (one import and call)
- game/colourPick.ts#besideColours; game/lineActions.ts#nextFreeColour; game/blueprintPick.ts#nodeDist; game/bridge.ts#listStations
- map/busStops.ts#metres; map/streetSnap.ts#endOf; map/basemap.ts#mix#viewLoadsGrids#onewayArrow; map/faceTones.ts#hex#mix
- game/terrainBlocks.ts, map/stationTool.ts, workers/realRoute.worker.ts, workers/lineProfile.ts, game/marketRule.ts, diagram/sheet.ts, diagram/waterReal.ts, ferry/route.ts, diagram/cut.ts: the constant lines only
- game/fareZonePaint.ts and every metresBetween reader above: the import line only
- game/palette.ts#hexInt#hexOf#mixHex; diagram/shared.ts#rgbOf; ui/thumbShade.ts#rgb; workers/clockEdits.ts#colourInt; workers/clockWordLines.ts#lineWord; map/lineToolAhead.ts#lineGuess; workers/clockMain.ts#hex; workers/stateRowsParts.ts#hex; workers/clockSaveOpen.ts (import)

## Done command and tests (budget: App logic)
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/boot-smoke.mjs --city nyc` (the one game run; colours, bus places and labels all draw on load)
- `node trainworld/checks/gates.mjs --change refactor`
- No unit test names these; none added (each is a one-line formula). No benchmarks.

## Estimate and builder
- Survey sizes: 40 min (distance) plus 20 (hex); with the extra constant sites, **55-65 min**.
- Builder: Neon (gemini-4-neon-medium) until 04:02, Astra after; the orchestrator picks.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing a player could tell; 111,320-form thresholds and labels move by up to 0.11%
gaps: diagram/regions.ts KM_PER_DEG and countryNear's km scales keep their own literals (other values)
