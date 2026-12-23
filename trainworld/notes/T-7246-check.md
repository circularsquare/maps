VERDICT: simplest

1. **Simpler model & player rules:** Both landings reuse the existing single source of truth with no parallel model or old-path fallback.
   - Landing 1 (T-7246) hides markers by the `noTrack` tier (10) already emitted by `TrackApi::marker_tiers` via `no_track_stop` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L696-L697), [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1515-L1517)), removes the unreachable `noTrack` hover branch in `stopMarkers.ts#words`, and routes clicks on drawn ports/BRT stations (`stationAt` in [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L62-L68), [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L96-L112)) through existing `isRefused` + `activate`.
   - Landing 2 (T-6907) folds duplicated timer/show logic in `flashTag` and `refuseMark` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1042-L1049), [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1238-L1245)) into one `holdTag`, storing the clicked Mercator point once (`map.unproject` + `toMerc01`) and projecting it in `afterMapFrame` via `overlay.mercToScreen` ([overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L357-L362)), matching [busStops.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busStops.ts#L169-L216).
   - Landing 1 — rule: While editing a train or tram line, only stations with track show stop markers, and clicking a drawn ferry port or bus station still says why it can't stop there; exceptions: tram stops keep their marker on a train line — keep (clicking one works and turns the line into a tram line, [edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L125-L129)); below zoom 9 or with stations hidden, clicking an undrawn port/BRT acts like empty map — keep (`stationAt` skips hidden stations, [rendererSelect.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererSelect.ts#L116-L118)).
   - Landing 2 — rule: Timed tags while editing a line stay pinned to their map spot for 4 seconds, hiding while off-screen or behind the globe and returning if brought back in time; exceptions: async waypoint refusals (`refuseAt`, [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L247-L252)) pin at the pointer position when the worker answers — keep (avoids plumbing click coords through the async edit queue for a rare case, and still follows the map once shown).

2. edit time ok
   - No sim changes or edit-path loops; `place()` skips DOM work for `noTrack` stations, `lineClick` adds one O(1) `isRefused` lookup on station clicks, and `afterMapFrame` does one `mercToScreen` projection only while a 4-second tag is active.

3. derived state: none
   - Landing 1 adds no state (keeps `tiers`). Landing 2 stores only the clicked map coordinate `[mx, my] | null` for the active 4-second tag, cleared by `hideTag()` alongside `reasonFor` and `reasonTimer` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1230-L1235)).

4. visible: as asked
   - Matches Anita's 12-20 answer for T-7246 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L234-L236)) and her 12-17 ask for T-6907 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L231-L233)).

5. limits: ok
   - No fixed speed/memory stop rules, no removed penalties/limits, and no track rule rows added or rewritten.

6. gaps: none
   - Readers/callers: `words`, `flashTag`, and `refuseMark` are private to [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts); `isRefused` is only called at [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L56) (note at [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L96) use optional chaining `tk.stops?.isRefused(...)` as `tk.stops` is optional outside line 42's guard).
   - Master claims verified: `no_track_stop` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1515)), `stops_tram` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L125) — plan writes shorthand `net/edit.rs:125`), `stationAt` lines ([lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L62), [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L96)), `REASON_MS` is the only timed map tag (`git grep REASON_MS` and `setTimeout` in `app/src/map/`), `context.json` notes ([context.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/context.json#L1267-L1268)), and `docs/ui-building.md` lines ([ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L1290), [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L1296), [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L1359)).
   - Budget & commands: matches `App logic` budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L186)): typecheck, 1 screenshot for landing 1, 1 game run for landing 2, no benchmarks, no new standing check. Standard worker commands (`npm run check`, `play.mjs`, `gates.mjs`) are allowed per [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py) (checked by reading the file; command execution is restricted in this read-only check).

## Goals

- Neither T-7246 nor T-6907 carries a goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L231-L236).
- goals: none further away

CHECK: PASS
