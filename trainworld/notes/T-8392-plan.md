# T-8392: smaller station size hides station dots sooner

Written by reading master at 6ee14cec5; zooms worked out by script from the ramps in the code. No build or game run.
**Hers, 12-29:** "maybe we could just have it be such that like if it would be below the floor, we dont show it at all" and "mostl yjust for these insane ppl who build really dense tram networks".

Worth doing: yes. At 100% and under, a one line tram stop's dot is on the floor at every zoom, so the slider does nothing.
**The rule afterwards:** a dot whose own size leaves less than 1 px of white inside its rim (radius under rim + 1 px) isn't drawn. Drawn dots keep today's size. Stops of a selected line, selected stations and hovered ones always show.

## Why not the whole floor
The floor (`dotCoverPx`) is 0.3 of one train line's width + rim + 1 px. Dots go below these zooms; "none" is no dot at any zoom (today all go below 9; platforms start at 14):

| Whole floor / **rim + 1 px** | 50% | 85% | 100% | 110% | 200% |
|---|---|---|---|---|---|
| Train, one line | none / **11.2** | 10.4 / **9.5** | 9.7 / **9.2** | 9.4 / **9** | 9 / **9** |
| Train, more lines | none / **10.1** | 9.3 / **9** | 9 / **9** | 9 / **9** | 9 / **9** |
| Tram, one line | none / **none** | none / **10.4** | none / **9.9** | 12.1 / **9.7** | 9 / **9** |
| Tram, more lines | none / **12.2** | 10.9 / **9.6** | 10.0 / **9.2** | 9.6 / **9.1** | 9 / **9** |

With the whole floor, every one line tram stop loses its dot at 100%. From zoom 11 in, dots and lines grow alike, so there a dot is nearly always or never under it. The smallest change is to leave out the line part: the slider then moves the zoom evenly, and the line width setting hides no dots. Tram at 70%: 11.5; at 60%: 13.2.
Her pictures, zoom estimated from place names: at 110% (about 9) all tram dots go; at 85% (about 10.9) they stay until the slider is at 75%.

## Steps
1. `stationGeometry.ts`: `dotFade(flags, radius, ring, pixel)` beside `dotRadius` in `DOT_GLSL`, and its CPU twin: (own radius - rim - 1 px) / 0.15 px, held to 0-1. That is a fade over 0.2 to 0.8 of a zoom level. "More lines" is the station flag there is (1); a bundle's width never counts.
2. `STATION_VS`/`STATION_FS`: a new `v_fade` times the dot's rim, white and crowd pie. Not `v_alpha`: its values mean blueprint. 1 for platforms, selected, hovered and kept stations; at 0 the dot is skipped.
3. Kept stations: `main.ts` passes the stops of the selected line or group, or the line being edited (worked out when selection or world changes); `syncSelection` writes them as 0.25 in `stationSelFlags`, with their list in its key. Hovering a line keeps none, since that would upload again on every move.
4. Connectors: `fillPairFlags` also stores the kind of the end that goes first (tram, tram with more lines, train, train with more lines) and whether both ends are kept; `BRIDGE_VS` fades by it. Bridges between platforms don't fade.
5. One `dotShown(rnd, i)` (kept, selected or hovered, or fade at least 0.5) in `rendererSelect.ts`. `stationAt` skips a station without it; hover, click, line, delete and blueprint tools all ask `stationAt`, so the click goes to the track there. `toolDelete.ts` `stationVisible` asks it too, or a delete click on track could take a stop nobody sees.

**Stays as it is:** station names (from zoom 12, trams 13) and capacity marks (from 12), which outlast a dot only for one line tram stops under about 65%; turn back signs; ridership circles; bus stops and ferries, which the slider never sized. Blueprint stations follow the rule. Drag boxes (their code says so on purpose) and fare zones still take every station inside.
**Work per frame:** one short sum per dot in the shader, fewer pixels, no loop on the page. An upload only when the selected line changes, as for a selected station.
**Production:** about +60 lines, nothing deleted. **Tests:** `stationWidth.test.ts` compares both twins of `dotFade` as it does `dotRadius`, and checks the bold numbers. `checks/station-geometry.mjs` stays green.
**Docs:** ui-map.md Dots, ui-panels.md Station size. No new strings. **Player notices:** yes. Changelog (other), draft: "a smaller station size now hides station dots sooner when zooming out"
**Time:** 75 minutes, Astra. **Waits for:** T-8357 (it rewrites the station loops in the same files).
**Done:** `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/map/stationWidth.test.ts`; `node trainworld/checks/station-geometry.mjs`. Screenshots of one dense tram city at 85% and 100%, zooms 9.5 and 11, one with a line selected.

## Orchestrator's calls (they win over the steps)
- The rule is the plan's: a dot goes when less than 1 px of white is left inside its rim. The line's width stays out of it.
- Every dot shows from zoom 13 in, whatever the slider says. Otherwise single line tram stops at 50% have no dot, and can't be clicked, until the platforms appear at 14.
- At 100% single line tram stops going at 9.9 instead of 9 is fine. Anita sees a before and after of a dense tram network.

## Production files
- `trainworld/app/src/map/stationGeometry.ts#DOT_GLSL#dotFade`, `trainworld/app/src/map/rendererShaders.ts#STATION_VS#STATION_FS#BRIDGE_VS`
- `trainworld/app/src/map/rendererDraw.ts#stationsPass#syncSelection`, `trainworld/app/src/map/rendererSelect.ts#stationAt#dotShown`, `trainworld/app/src/map/toolDelete.ts#stationVisible`
- `trainworld/app/src/map/rendererParts.ts#DrawOptions`, `trainworld/app/src/main.ts` (draw options), `trainworld/app/src/map/stationWidth.test.ts`
- `trainworld/docs/ui-map.md`, `trainworld/docs/ui-panels.md`, `trainworld/changelog/next.json`
