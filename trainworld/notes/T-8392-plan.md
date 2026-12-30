# T-8392: smaller station size hides station dots sooner

**Call made mid-build, 12-30 01:39 (orchestrator, to t8392):** Neon review: trainworld/notes/T-8392-review.md in the main folder, FIX 2, both small. (1) blueprintBox.ts:647 keeps a zoom-9 cutoff of its own: remove it, stationAt and movePlanStationAt decide with dotPickable. (2) main.ts: the redraw must also follow the kept stops (lineDraft / keptStops), so that a stop added or removed while editing with the game paused shows at once. Also + 0.5 before int() at a_bflag.y in rendererShaders.ts. Then typecheck, stationWidth.test.ts, shader-varyings.mjs, gates. No game run: a look agent does the Vienna pictures.

Written by reading master at 6ee14cec5; zooms worked out by script from the ramps in the code. No build or game run. Includes the orchestrator's calls and the gaps in `T-8392-check.md`.
**Hers, 12-29:** "maybe we could just have it be such that like if it would be below the floor, we dont show it at all" and "mostl yjust for these insane ppl who build really dense tram networks".

Worth doing: yes. At 100% and under, a one line tram stop's dot is on the floor at every zoom, so the slider does nothing.
**The rule afterwards:** below zoom 13, a dot whose own size leaves less than 1 px of white inside its rim fades out and can't be clicked. From 13 in every dot shows. Selected and hovered stations and the stops of a selected or edited line always show. Drawn dots keep today's size.

Not the whole floor (`dotCoverPx`: also 0.3 of a line's width): by that, one line tram stops have no dot at 100%, and nobody has one at 50%. Dots go below these zooms (today all below 9; platforms start at 14):

| Dot | 50% | 70% | 85% | 100% | 110% | 200% |
|---|---|---|---|---|---|---|
| Tram, one line | 13 | 11.5 | 10.4 | 9.9 | 9.7 | 9 |
| Tram, more lines | 12.2 | 10.1 | 9.6 | 9.2 | 9.1 | 9 |
| Train, one line | 11.2 | 9.9 | 9.5 | 9.2 | 9 | 9 |
| Train, more lines | 10.1 | 9.2 | 9 | 9 | 9 | 9 |

## Steps
1. `stationGeometry.ts`: `dotRank(flags)` gives 0 to 3 in the table's order (tram adds 0, train 2, more lines 1), in GLSL and TypeScript. `dotFades(zoom, radius, ringPx)` gives five numbers: for each rank (own radius - rim - 1 px) / 0.15 px, or (zoom - 12.8) / 0.2 if that is more, held to 0-1; rank 4 (kept) is always 1. Below zoom 9 ranks 0 to 3 are 0. `StationStyle.fades` holds them, set once a frame in `frameSetup`.
2. `STATION_VS`: `u_fades[dotRank(flags)]`, or 1 when selected, kept (`a_sel` 0.25) or `v_hot`; at 0 the dot is skipped. A new `v_fade` goes to `STATION_FS`, not `v_alpha`, whose values mean blueprint. Platforms get 1, as zoom is past 13.
3. `STATION_FS`: both layers times `v_fade`. While it is under 1, the dark layer draws only the rim (`outer - inner`), as it does for a blueprint switched off; else dark shows through the half faded white as gray.
4. Kept stops: `main.ts` passes the stops of the selected line, group or line being edited, worked out when selection or world changes. `syncSelection` writes 0.25 for them, with the list in its key. Hovering a line keeps none: it would upload on every move.
5. Connectors: `fillPairFlags` takes the lower rank of the two ends (4 when selected or kept) and stores it in `a_bflag.y` as blueprint + 2 * rank. `BRIDGE_VS` unpacks it and uses `u_fades`; `v_hot` stays at 1.
6. `dotShown(rnd, i)` in `rendererSelect.ts`: selected, kept, hovered, or fade at least 0.5. Asked by `stationAt` and by the delete tool's `stationVisible` (or a click on track could delete a stop nobody sees). `stationsPass` keeps the hovered stations in `rnd.hotStations`, since `hotPairs` writes over `rnd.hotList`. `movePlanStationAt` skips a station whose fade is under 0.5; that also stops it picking one below zoom 9, where none is drawn.

**The check's gaps against the code:** all four are real. Two get smaller: the fades are worked out once on the page, so there is no second copy of the rule and zoom goes through one function; and `a_bflag` stays two numbers, so `stationCull.ts` and its other readers, which copy it or read only the first, don't change.
**Stays as it is:** names (from zoom 12, trams 13), capacity marks, turn back signs, ridership circles, bus stops and ferries. Blueprint stations follow the rule. Drag boxes and fare zones still take every station inside.
**Work per frame:** five sums, one lookup per dot in the shader. **Production:** about +75 lines. Dearest: the shaders and kept stops, about 20 each. Nothing deleted.
**Tests:** `stationWidth.test.ts`: `dotRank` alike in both copies; the table; all 1 at zoom 13 and 50%. `station-geometry.mjs`: its styles get `fades`; a hidden dot isn't picked, a selected, kept or hovered one is.
**Picture:** `artifacts/trainworld/perfbench/saves/ref-vienna.save`, a player's Vienna: 30 tram lines, 393 tram stops within 10 km (counted from an older reading of the save). Center [16.351, 48.215], master and tree: zoom 9.5 at 100% (one line trams go), 10 at 100% (halfway through the fade: no gray), 11 at 70% (go), 11 at 70% with a tram line selected (its stops stay), 13 at 50% (all show). If the dots don't go in two runs, stop and report. Denser spare: Tokyo, `artifacts/trainworld/scratch/t7491/community/whigy6j9-r11.save`, 658 tram stops, slow to open. Her Guangzhou save isn't in the folders searched.
**Docs:** ui-map.md Dots, ui-panels.md Station size. No new strings. **Player notices:** yes. Changelog (other), draft: "a smaller station size now hides station dots sooner when zooming out"
**Time:** 80 minutes, Astra. **Waits for:** T-8357 (same files).
**Done:** `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/map/stationWidth.test.ts`; `node trainworld/checks/station-geometry.mjs`; `node trainworld/checks/shader-varyings.mjs`; the pictures.

## Production files
- `trainworld/app/src/map/stationGeometry.ts#DOT_GLSL#dotRank#dotFades#StationStyle`, `trainworld/app/src/map/rendererShaders.ts#STATION_VS#STATION_FS#BRIDGE_VS`
- `trainworld/app/src/map/renderer.ts` (uniform lists, first `stationStyle`, `hotStations`), `trainworld/app/src/map/rendererDraw.ts#frameSetup#stationsPass#useBridges#syncSelection`, `trainworld/app/src/map/rendererParts.ts#DrawOptions`
- `trainworld/app/src/map/rendererSelect.ts#dotShown#stationAt`, `trainworld/app/src/map/movePlan.ts#movePlanStationAt`, `trainworld/app/src/map/toolDelete.ts#stationVisible`, `trainworld/app/src/main.ts` (draw options)
- `trainworld/app/src/map/stationWidth.test.ts`, `trainworld/checks/station-geometry.mjs`, `trainworld/docs/ui-map.md`, `trainworld/docs/ui-panels.md`, `trainworld/changelog/next.json`
