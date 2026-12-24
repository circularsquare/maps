VERDICT: simplest

1. **Simplest model & rule**
   - The check-and-re-route model is the simplest that covers both thin coastal land and small open-sea islets omitted at zoom 8–10 without rasterizing hundreds of km at 2.5 m or adding a second router; no old model is kept beside it.
   - rule: A ferry route of any length stays at least 5 m off land (3 m in short narrow canals) on the detailed map, or is refused if no water path exists; exceptions: straight open-sea legs over 400 km (`straightLeg`, [route.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ferry/route.ts#L893-L999), up to 64 coarser tiles) — keep (checking zoom 12 across a 5,000 km ocean leg would fetch hundreds of tiles for little gain); OSM line-only piers not cut out of water polygons — keep (short legs cannot see them either); existing saved routes until edited ([ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L237-L238)) — keep.

2. **Edit time**
   - edit time ok
   - Ferry routing runs asynchronously in [ferryWater.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/ferryWater.worker.ts#L243-L268) only while drawing, never in the sim or on track/station edits. (Note: the worker's single FIFO queue blocks `port` and `probe` clicks behind a running `line` search, and [ferryWater.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ferry/ferryWater.ts#L50-L53) times them out at 40 s.)

3. **Derived state**
   - derived state: none
   - `landOn` and `sailAround` run inside `routeLeg` and return the existing `LegRoute` / `Piece[]` shape; no new cache or synced state is added.

4. **Visible extras**
   - visible: as asked
   - No new controls or strings; the plan ([T-7622-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7622-plan.md#L5-L6)) already flags the new refusal at dams/dikes for an ack to Anita.

5. **Limits and stop rules**
   - limits: two fixed-seconds stop rules in [T-7622-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7622-plan.md#L59-L60) ("over 20 s cold") and [T-7622-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7622-plan.md#L100-L101) ("adds over 30 s"). Replace with a comparison against master in the same run or a work count (extra tile fetches / searches), especially since cold network tile latency is noisy. No penalty, rule, or test limit is removed; not a track-rules change.

6. **Gaps**
   - gaps:
     1. **Wait, cheaper ways, and what the player sees**:
        - *Checking only coast cells* (where coarse `R.dist` is small) would skip open-water zoom-12 tiles and cut much of the ~380-tile wait on Marseille–Venice, **but** it weakens the rule: open-sea islets omitted by zoom 8–10 (5,862 of 7,208 islands in the plan's count) would still be crossed. If the rule includes islets, all zoom-12 tiles along coarse pieces must be read.
        - *Showing the coarse route first and refining it* requires a multi-reply streaming protocol across [ferryWater.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/ferryWater.worker.ts#L257-L259), [ferryWater.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ferry/ferryWater.ts#L27-L31) (which drops `waiting` on the first message), and [ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L1195-L1215), plus handling Finish while refining (and the risk of refusing a route the player just saw). Not simpler.
        - *What the player sees now*: [ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L1212-L1214) shows only a straight grey dashed line. The plan's claim ([T-7622-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7622-plan.md#L61)) that the player "can go on drawing" is only half true: existing-port clicks and waypoint drags supersede the search, but clicking a new shore port queues `port` behind the running `line` search ([ferryWater.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/ferryWater.worker.ts#L248-L266); [T-7603.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7603.md#L43-L44)) and hits a 40 s timeout ([ferryWater.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ferry/ferryWater.ts#L51-L53)).
        - *Easy wait fixes missing from the plan*: (a) require `landOn` to deduplicate and fetch all zoom-12 tiles for the leg in **one** `load()` batch (fetching per segment would serialize requests); (b) raise `PARALLEL` from 8 to 16 up front rather than only after Venice exceeds 20 s; (c) note that `KEEP_TILES = 160` ([ferryWater.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/ferryWater.worker.ts#L27)) is smaller than Venice's ~380 zoom-12 tiles, so "nothing once cached" ([T-7622-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7622-plan.md#L56)) will not hold if a port is moved and the leg re-searches.
     2. **Looping and worse routes in `sailAround`**:
        - *Infinite recursion risk*: [T-7622-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7622-plan.md#L38-L39) moves stretch ends outward to `pointOpenInTile` or to the leg's own ends and calls `routeLeg`. If ends reach `a` and `b` (or stay > ~4–5 km apart without shrinking), `routeLeg` runs `twoLevel` -> `landOn` -> `sailAround` -> `routeLeg` with no recursion-depth cap and no strict-shrinking check (only the outer loop has a 3-round cap). Fix: pass a recursion depth cap (or refuse to re-call `routeLeg` unless the stretch is strictly shorter than the leg) and never call `routeLeg(a, b)` on the same endpoints.
        - *Worse route / slow refusal*: on a spit longer than 20 km, a 20 km reach can make a hairpin detour around the tip and back (still on water, unlike master's land-crossing). On a real blockage (dam/dike), trying reaches 2, 6, and 20 km each with 3 widenings (up to 120 km pad) × 3 `END_RUNGS` runs up to 9 coarse searches before refusing; cap or bail early when a reach's widest box already covers the next reach.
     3. **Refusal at a real strait or canal**:
        - `tileSegClear` ([route.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ferry/route.ts#L840-L864)) checks raw `tile.polys` and ignores `tile.bridges` (`BRIDGE_GAP_M = 60`, [route.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ferry/route.ts#L41)). For a single bridge on a long leg, `sailAround` at 2 km reach (4 km stretch) drops to a fine raster (`box.cell <= FINE_CELL_M`), which fills bridges and skips `landOn`. **However**, along a > 4–5 km narrow strait or a canal with multiple bridges within `reach`, merging touches closer than `reach` produces a > 5 km stretch that `routeLeg` searches *coarse* again—re-running `landOn` and falsely refusing a passable strait/canal. Fix: split any merged touch span longer than `FINE_STRETCH_M` (e.g. ~4 km) or cap merged span length so `sailAround` actually drops to fine cells, and test a bridged canal/strait case.
     4. **Nightly check claim is inaccurate**:
        - [standing.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/standing.mjs#L81) runs `t2192-ferry-routes.mjs` with `URL`, which enters `browser(url)` ([t2192-ferry-routes.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2192-ferry-routes.mjs#L245-L286)). Line 273 only runs `[...NINE, 'rockaway', 'helsinki']`, not all of `CASES`. Adding Marseille–Genoa and Marseille–Venice to `CASES` affects Node mode, not the nightly browser run.
     5. **Readers, commands, and budget**: readers match master (`routeLeg`, `twoLevel`, `planCuts`, `assembleLine`, `lineTiles`, `tileSegClear`, `pointOpenInTile`); all planned commands (`npm run check --prefix trainworld/app`, `node trainworld/checks/t2192-ferry-routes.mjs`, `venv/Scripts/python.exe trainworld/tools/changelog.py add --area other --fix ...`, `play.mjs`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L63-L92) and fit the App logic budget row.

## Goals
- T-7622 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L233).
- goals: none further away

**Fixes needed in [T-7622-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7622-plan.md) before launch:**
1. Replace the fixed 20 s / 30 s stop rules with a comparison to master in the same run or a tile/search work count.
2. Add a recursion-depth cap and strict-shrinking guard to `sailAround -> routeLeg` (never re-search the same endpoints), and cap/split merged touch spans so a long narrow strait or multi-bridge canal actually drops to fine cells instead of looping or falsely refusing.
3. Specify single-batch tile loading in `landOn` (deduplicate all tiles for the leg before calling `load`), consider raising `PARALLEL` (and `KEEP_TILES`) up front, and correct the `t2192-ferry-routes.mjs` nightly claim and the "can go on drawing" worker-queue note.

CHECK: PASS WITH FIXES
