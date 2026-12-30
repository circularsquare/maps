VERDICT: simplest

1. Simplest model: one Voronoi rule over real cells and inferred empty neighbor places draws both interior and outer/gap edges without adding an H3 polygon library or leaving parent/child slivers, and replaces the old radius-clipped loop and 8-stop color scale outright ([T-8482-plan-L2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8482-plan-L2.md#L8-L11), [T-8482-plan-L2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8482-plan-L2.md#L83-L84)).
   rule: Modeled areas are colored as hexagons from 0 min (light yellow) to 10 h (dark red), with longer trips keeping dark red and unmodeled gaps staying clear; exceptions: none.

2. edit time ok
   Everything added runs only while `travelOpen` is true ([travelTime.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8482/trainworld/app/src/map/travelTime.ts#L176-L186)), which closes whenever `tool !== "select"` or `linking !== null` ([travelState.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8482/trainworld/app/src/map/travelState.ts#L47)). `emptyPlaces` uses a spatial bucket grid rather than an all-pairs scan ([T-8482-plan-L2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8482-plan-L2.md#L29)), and no work is added to edits, trials or previews.

3. derived state: cached `ownership` grid (area index per pixel) in `startTravelTime` / `travelPicture.ts`; must be replaced when the view box (`W, H, x0, x1, y0, y1`), resolution (`res`), or drawn cell centers/radii change (including when a busy city's reply arrives), and dropped when the tool closes (`travelOpen` becomes false / `travelPicture` clears).
   Recomputing it on every hover would re-run `emptyPlaces` and the Voronoi loop on each mouse move instead of a linear `paint` pass. Scale position and duration text reuse single owners (`travelPosition` in [travelState.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8482/trainworld/app/src/map/travelState.ts#L100-L105), `tDurationMin` in [intl.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/intl.ts#L139-L144)).

4. visible: Version B of the scale (pink `#f0609a` instead of red `#f4534c` at the fifth stop) was not asked for and waits for her yes; the plan already defaults to Version A unless she picks B ([T-8482-plan-L2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8482-plan-L2.md#L5), [T-8482-plan-L2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8482-plan-L2.md#L80-L81), [T-8482-plan-L2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8482-plan-L2.md#L96)).

5. limits: ok
   No fixed speed or memory pass mark (click times are only noted, [T-8482-plan-L2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8482-plan-L2.md#L90)); no penalty, refusal, test limit or track rule row is added, loosened or removed.

6. gaps:
   - **Step 4 in `watchTravel` breaks `travelState.test.ts`**: putting `loadMarketRows()` in `watchTravel` ([T-8482-plan-L2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8482-plan-L2.md#L40)) will fire when [travelState.test.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8482/trainworld/app/src/map/travelState.test.ts#L91-L93) sets `travelOpen.value = true` under `vite-node`, where `loadMarketRows()` calls `patientFetch` on `file://.../market-rows.json` and `fetchMarketDrives()` with 16 s of retries ([marketRule.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/marketRule.ts#L213-L255)). Move the one-line `void loadMarketRows()` to the `travelOpen` effect in `startTravelTime` ([travelTime.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8482/trainworld/app/src/map/travelTime.ts#L176-L184)), which already imports `loadMarketRows` ([travelTime.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8482/trainworld/app/src/map/travelTime.ts#L6)) and keeps `travelState.ts` free of network fetches.
   - **Minor factual/implementation notes**:
     - `loadMarketRows()` fetches both `market-rows.json` (14.9 MB) and `market-drives.bin` (12 MB) ([marketRule.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/marketRule.ts#L242-L254)), and `TripGraph.tsx:166` is an additional unlisted reader ([TripGraph.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TripGraph.tsx#L166)).
     - For Step 2's ownership cache, `rasterBox` and worker `parts` are newly allocated on every `ask` ([travelTime.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8482/trainworld/app/src/map/travelTime.ts#L112), [demandWorkerTravel.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8482/trainworld/app/src/workers/demandWorkerTravel.ts#L107)), so cache hits must compare box values and cell centers/radii by value rather than object reference.
   - Verified ok: all commands (`npm run check`, `npm run test:ts` on `src/map/*.test.ts`, `node trainworld/checks/play.mjs`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L305), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L495-L506); matches App logic budget; `player-big.save` exists; `travelPicture.test.ts` cites existing heading `## Travel time to here` ([ui-demand-views.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-demand-views.md#L55)); German `tDurationMin(600)` is `"10 Std."` ([intl.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/intl.ts#L113)).

## Goals

- No goal tag on `T-8482` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L212-L214)).
- goals: none further away ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58)).

CHECK: PASS WITH FIXES
