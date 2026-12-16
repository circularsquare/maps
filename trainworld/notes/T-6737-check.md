VERDICT: simplest
The sim already sends each anchor station's per-track polylines across joints (`station_platform_way`, [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L895-L900)), and `platformWayLine` ([stationGeometry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationGeometry.ts#L188-L242)) already samples each track at 13 points; keeping the lateral offsets from that same loop and feeding a sparse `RG32F` strip-offset texture (mirroring `u_stline`) avoids new sim/WASM calls, save fields, or culling changes.

2. edit time ok
`platformWayLine` runs only for rebuilt/dirty stations in `PlatformLines.of`/`peekOf` ([platformLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/platformLines.ts#L155-L202)), `buildStations`' strip loop ([networkStations.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkStations.ts#L580-L639)) already visits stations once per build, and the new strip-offset buffer is empty on saves without spacing-change stations.

3. derived state: `lineOffs` alongside `line` in `PlatformLines` ([platformLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/platformLines.ts#L32)) and on `ClockNode`/`TrackNode`, compared by identity in `nodeSame` ([stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L587))
Computed in one pass with the box line from `station_platform_way` and invalidated in the same `keptAnchored` cache entry; strip-offset rows are rebuilt with `stationPlatforms`.

4. visible: as asked
Grey platform strips narrow and widen with the tracks along the platform, and the white box spans the widest point so no rail leaves it; the hover ghost and end stations remain unchanged until their follow-ups.

4b. limits: ok
No fixed speed or memory stop rules (stop rule is visual on screenshots); no penalties, track rules, or test limits are removed.

5. gaps: 3 small fixes before launch
- **Missing caller `clock.worker.ts:1213`:** `platformWayLocal` ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1213-L1223)) indexes `platformWayLine(...)` directly as a `Float32Array` (`wl[midIdx]`, `wl.length`, `wl[i]`). Changing `platformWayLine`'s return type to include the lateral table breaks typecheck unless `clock.worker.ts#platformWayLocal` is added to Changes/Production files to unwrap `.line`. All other readers in the plan's table were verified by `git grep`.
- **Side platforms on a narrow-to-wide station ([networkStations.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkStations.ts#L602-L617)):** When a side-platform station's home piece `pe0` is an unspread 4 m double (`drawnEach === false`) reaching into a 12 m double (`n.lineOffs` present), lines 607 and 616 emit mode 4 (screen-px `dblOut`, which the plan leaves without offset rows), drawing the grey side platforms inside the 12 m rails. Fix: `const each = drawnEach(pe0, edgeDraw.get(piece!)) || !!n.lineOffs;` so side platforms across a spacing change emit mode 3 with the lateral table.
- **`flat` `v_w` in `PLATFORM_VS` / `PLATFORM_FS` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1074), [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1167)):** `v_w` is `flat` and used in `PLATFORM_FS` for edge AA (`:1191`) and boarding/disembarking chevrons (`:1194`). With per-vertex widths (including vertices collapsing to `w = 0`), a `flat` `v_w` gives each triangle the provoking vertex's width (`aa = 0.5` if pinched). Change `flat out`/`flat in float v_w` to interpolated `out`/`in float v_w` (add `PLATFORM_FS` to step 7 and Production files; also note `renderer.ts` updates `this.tex` at [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L119) and `this.platU` at [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L435)).
- Done commands, fixture, and tests are sound; no off-by-default setting and no edit-pricing path touched.

6. No goal tag on `T-6737` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L848-L850).
goals: none further away
Purely app-side station platform rendering with 0 track rules added or removed in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L199) (T8 unaffected) and no whole-save edit work (P1–P2 unaffected).

CHECK: PASS WITH FIXES
