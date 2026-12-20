VERDICT: simplest
Single owner in [stationGeometry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationGeometry.ts) (constants + TS + spliced GLSL, tested by JS shims in [stationWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationWidth.test.ts)) matches the existing `BOX_HW_GLSL` pattern ([stationGeometry.ts:725-739](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationGeometry.ts#L725-L739)) and avoids GPU readback. Folding `waysFrom` into `waysThrough` removes a pure duplicate.

2. edit time ok
Renderer and CPU picking only; no sim changes, scans, or caches touched. Adds one conditional `TRAM_DOT` multiply in [stationGeometry.ts:637](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationGeometry.ts#L637).

3. derived state: none
`kind.flags` already carries `ST_TRAM` from `n.stations[i * 3 + 2]` across every dot-mode caller ([rendererSelect.ts:51-54,60-62](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererSelect.ts#L51-L62), [movePlan.ts:358](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/movePlan.ts#L358), [stationTool.ts:404](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L404)); [rendererDraw.ts:90](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L90) only runs in `boxes` mode and reads `.halfWidth`.

4. visible: as asked
Zoomed-out tram stop selection ring, glow, demand-bubble cut-out, and click target shrink to match the drawn tram dot (`TRAM_DOT = 0.7`, [TASKS.md:1001-1003](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1001-L1003)); no new UI or player text.

4b. limits: ok
No fixed speed/memory stop rule (stop rule is the new tram-dot parity assert failing on master); removes no penalty, rule, or test limit; adds/rewrites 0 track rule rows.

5. gaps: missed `waysFrom` reader in `checks/station-geometry.mjs`
- [checks/station-geometry.mjs:18,35-36](file:///C:/Users/anita/projects/maps/trainworld/checks/station-geometry.mjs#L18-L36) imports and calls `waysFrom([0,0,0,100,0,0],30,1)` and asserts projection onto the polyline (`[30, 0]`). Deleting `waysFrom` breaks this standing check. Fix: add `trainworld/checks/station-geometry.mjs` to Readers and Production files, switch its import/call to `waysThrough`, and add `node trainworld/checks/station-geometry.mjs` to the Done command.
- Minor: [stationGeometry.ts:751](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationGeometry.ts#L751) `centreAt` is currently non-exported; note that it must be exported for [stationWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationWidth.test.ts) to test parity against `CENTRE_AT_GLSL`.
- All other readers (`TRAM_DOT`, `PLAIN_COVER`, `centreAt`, `stationAnnexes`, `ANNEX_SINK`, `StationShape.dot`, `waysThrough`) match the plan's table. No new off-by-default setting and no edit pricing path touched.

6. goals: none further away
[TASKS.md:1001](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1001) carries no goal tag; nothing in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true and no new refusal is introduced.

CHECK: PASS WITH FIXES
