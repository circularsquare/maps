VERDICT: simplest

1. **Simpler model & rule**
   - No simpler model exists, and nothing old is kept beside the new: the 6 `makeAnchor(g.origin...)` calls, 2 of 3 box tests, 2 of 3 nearest-point loops, and 2 box loops in `diagramGraphs` are deleted.
   - rule: Every region in the schematic is drawn on the side of the world nearest its own middle (the middle of the narrowest longitude span holding it); exceptions:
     1. Thin lines (`lineBeside` in [busGraph.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/busGraph.ts)): follow route points one by one (`worldsEast` from the previous point) and shift the whole line to the stop that put it in the region — **keep** (without it, a ferry > 180° like New York–Yokohama via Suez tears at the opposite meridian).
     2. Lone bus/ferry region whose stops span > 180° (`frameOf` in [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L127-L131)): takes `lonMiddle` from route points instead of stops — **keep** (without it, a lone Suez ferry wraps the wrong way).
     3. Placing separate regions (`placeParts` in [regions.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/regions.ts#L173-L201)): keeps the world-map cut at 180 between separate regions — **keep** (moving the cut would rearrange other players' multi-region drawings).

2. **edit time ok**
   - Every caller of `postDiagram()` is gated on `postCfg.diagramOn` ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1196), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1209), [clockFollowUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUp.ts#L161), [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L1173)), so edits with the map up do zero new work.
   - With the schematic open, `lonMiddle` only sorts when span > 180°; everything else is O(1) rounding per piece/node/point/ring, and over 180 it avoids fetching 474–3,869 distant zones' water masks.

3. **derived state: none**
   - No new cache, table, or synced copy. `diagramPts` in [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L36) still keys on `${lng},${lat}` because all anchors are now `round = true`.

4. **visible: as asked; controls: none new**
   - Ferries and nearby trains across 180 draw properly; away from 180 nothing changes; no new strings or UI controls.

5. **limits: ok**
   - No fixed speed or memory stop rules, no penalties/refusals/limits loosened, and no track rule rows added or changed.

6. **gaps: two fixes needed (plus one minor edge case)**
   - **Fix 1 — `mergeBusesIntoGraphs` box over 180 ([view.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/view.ts#L443-L449)):** The plan only updates `mergeBusesIntoGraphs` to use `stopNear`, leaving `boxes[gi]` built with plain `min`/`max` over `nodeLngLat(g)` (`-180..180`). For a rail region spanning 180 (case 3: trains on both sides of 180), `boxes[gi]` becomes `[-179.9, ..., 179.9]`, so `stopNear` will match every bus stop in the world at that latitude when "Redraw with buses" is used. Fix: hold `lng[i]` near `g.origin[0]` with `lonNear(lng[i], g.origin[0])` when building `boxes[gi]`, as `zoneFrame` does.
   - **Fix 2 — Typical-save master baseline missing ([T-4248-L3-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4248-L3-plan.md#L137-L138)):** The plan tells the worker to verify `twDiagram`'s `regions`, `complexes`, `pieces` and `box()` on the typical save equal master's to the last digit, but no master figures are recorded (plan line 5: "No game was run"), and a worker only runs its own tree's Vite. Record master's figures in the plan or move that comparison to the orchestrator at landing.
   - *(Minor)* In [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L132-L135), if `all` (first graph of lone bus/ferry lines) uses `round = false` and is reused for a single region whose stops are on one side of 180 (span ≤ 180°) while its route loops across 180, the route would tear. Using `round = true` on `all` too (matching `diagramFrame`) avoids this at zero cost.
   - *Verified ok:* All worker commands (`npm run check`, `npm run test:ts`, `gates.mjs`, `agent_cargo.py wasm`, `play.mjs --cores 1`) match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py) and the App logic budget; `thin.test.ts` and `graph.test.ts` exist; changelog area `schematic` is valid ([changelog-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/changelog-style.md#L12)); [over180.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ferry/over180.test.ts#L1) currently cites only `docs/world.md "Clock worker, renderer and pick"`, so the worker should add `docs/ui-diagram.md "Regions"` there as the plan notes.

## Extra questions
- **Every reader of a region's `origin` covered?** Yes. All 6 `makeAnchor(g.origin...)` readers ([regions.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/regions.ts#L26), [busGraph.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/busGraph.ts#L130), [view.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/view.ts#L164), [view.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/view.ts#L256), [view.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/view.ts#L571), [view.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/view.ts#L1135)) move to `graphAnchor(g)`. The only other reader is [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L87), which reads `origin[1]` (latitude) only. (`mergeBusesIntoGraphs` at [view.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/view.ts#L445) reads `nodeLngLat(g)` without `origin[0]`, flagged in Fix 1 above.)
- **Drawing away from 180 bit-for-bit the same?** Yes. In [geo.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/geo.ts#L52), `toHeld(x, a)` returns `0`/`-0` whenever `|x| < EARTH_C / 2`, so `writeLocal`, `toLocal`, and `anchorShift` produce identical IEEE-754 bits away from 180; `toLngLat` ([geo.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/geo.ts#L235)) has `Math.floor(mx) === 0` for all `lng` in `[-180, 180)`; and `worldsEast`, `lonNear`, `lonGap`, and `lonMiddle` are no-ops away from 180.
- **Simpler place to decide the side?** No. `clockPost.ts` is the first place regions exist and already chooses `g.origin` to project float32 local units; deciding any later would mean `DiagramGraph` is already torn before `view.ts` or `diagram.worker.ts` sees it.

## Goals
- T-4248 has no goal tag in its head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L242)).
- goals: none further away

CHECK: PASS WITH FIXES
