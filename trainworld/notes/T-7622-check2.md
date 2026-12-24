VERDICT: simplest

1. **Simplest model & rule**
   - Testing the coarse middle piece against the tiles `twoLevel` already holds (`get`, [route.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ferry/route.ts#L1266)) and re-routing only touched stretches via `routeLeg` is simpler than the first plan (no zoom-12 scan of the whole route, single 1.5 km reach, no escalating retry loop, no new refusal, no worker changes) and keeps no old model beside it.
   - rule: A long ferry route avoids land shown on the coarse tiles it was searched on, re-routing touched stretches on fine cells and keeping the coarse stretch only if no fine water path exists; exceptions: islets omitted from coarse zoom tiles — keep (checking zoom 12 across the whole leg was the rejected first version, adding up to ~20 s and ~380 tiles on Venice, and zoom 9 doesn't draw them on the basemap either); straight open-sea legs over 400 km (`straightLeg`, [route.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ferry/route.ts#L893-L999)) — keep (up to 64 tiles with zoom-12 end checks); OSM line-only piers not cut out of water polygons — keep (short legs cannot see them either); dams/dikes with no water way around — keep (avoids adding a new refusal); existing saved routes until edited ([ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L237-L238)) — keep.

2. **Edit time**
   - edit time ok
   - Ferry routing runs asynchronously in [ferryWater.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/ferryWater.worker.ts#L155) only while drawing/editing a ferry line, never in the sim or on track/station edits. Legs up to ~4 km and long legs that touch no land add only a few ms against already-loaded tiles.

3. **Derived state**
   - derived state: none
   - `landOn` and `sailAround` run inside `twoLevel` and return the existing `LegRoute` / `Piece[]` shape; no cache or synced state is added.

4. **Visible extras**
   - visible: as asked
   - Marseille–Genoa and Marseille–Venice go round the headlands, Messina shore, and the Lido; no new controls, refusals, or strings.

5. **Limits and stop rules**
   - limits: ok
   - The fixed-seconds stop rules from [T-7622-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7622-check.md#L20) are gone; [T-7622-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7622-plan.md#L64-L65) uses work counts (> 6 re-searched stretches, > 40 tiles over master) and reports times next to master's from the same run. No penalty, rule, or test limit is removed; not a track-rules change.

6. **Gaps**
   - gaps:
     - **First-check issues verified gone**: recursion is capped by `depth` (0 -> 1 -> 2, [T-7622-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7622-plan.md#L45-L46)); false refusals at bridged straits/canals are gone because `sailAround` keeps the planned stretch when no fine path is found ([T-7622-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7622-plan.md#L43-L44)); nightly check ([standing.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/standing.mjs#L81), [t2192-ferry-routes.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2192-ferry-routes.mjs#L273)) and worker queue notes ([T-7622-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7622-plan.md#L62)) now match master.
     - **Propagate `reason: "tiles"` in `sailAround`**: [T-7622-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7622-plan.md#L43) says "No way found: the planned stretch stays." Specify that only `no-water-path` keeps the planned stretch while `reason === "tiles"` returns immediately (matching `routeLeg` at [route.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ferry/route.ts#L1104) and `twoLevel` at [route.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ferry/route.ts#L1267)), so superseded searches (`loadFor` returning `null`) and tile failures still abort cleanly.
     - **Forward `depth` in `sailPlan`**: [route.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ferry/route.ts#L1048) calls `routeLeg` without `depth`; pass `depth` through `sailPlan` so `depth` is strictly monotonic even if a merged repair stretch ever exceeded `ONE_SEARCH_M` (400 km).
     - **Readers, commands, and budget**: readers (`routeLeg`, `twoLevel`, `lineTiles`, `tileSegClear`, `pointOpenInTile`) and doc headings ([track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L3477-L3498)) match master; all commands (`npm run check --prefix trainworld/app`, `node trainworld/checks/t2192-ferry-routes.mjs`, `play.mjs`, `gates.mjs`, `changelog.py add --area other --fix --task T-7622`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L280-L306) and [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58), and fit the App logic budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L186)).

## Goals
- T-7622 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L233).
- goals: none further away

**Fixes needed in [T-7622-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7622-plan.md) before launch:**
1. In step 3, state that `sailAround` keeps the planned stretch only on `no-water-path` and returns immediately on `reason: "tiles"`.
2. In step 4, have `sailPlan` forward `depth` to `routeLeg` so `depth` can never reset to 0.

CHECK: PASS WITH FIXES
