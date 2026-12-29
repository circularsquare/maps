VERDICT: simplest

1. One required 4-float record `[lengthM, capacity, count, kind]` per line replaces both `lineCars` and `lineCapacity`, deletes all sentinel encodings (`BOAT_CAR`, `BUS_CAR`, `CABIN_CAR`, `CABIN_BELOW`, `TRAM_MARK`, `carsOf`, `vehicleLengthM`), removes the capacity fallback in [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L833-L850), and uploads directly as `rgba32f` with no repacking loop or old-path fallback.
   - rule: a line's vehicles are drawn, held apart, heard, charted, and explained in the stop-time hover by the line's stored mode and track kind, never by length or speed; exceptions: none.

2. edit time ok
   - [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L827-L833) fills one O(lines) `Float32Array` instead of two; [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L149) keeps it in `SAME_FIELDS`; [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L835-L850) drops the per-upload JS repacking loop; [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L387-L401) adds an O(1) `net.edge_kind[e as usize]` lookup inside the existing loop.

3. derived state: none
   - The vehicle array is built in [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L827-L833) in the same place `lineCars`/`lineCapacity` were, with no new cache or refresh points. `stretchTip` ([LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L569-L578)) reads the reason already decided by `line_stretch_speeds` ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L372-L408)).

4. visible: as asked
   - Current fleets draw, hold, sound, chart, and show the same hover tooltips as on master (preserving the 75 km/h top-speed tie on raised street tram track pending Track lead's call); no new strings.

5. limits: ok
   - No fixed speed/memory stop rule, no loosened refusal or test limit, and no track rule row change.

6. gaps: two small gaps to fix before launch
   - **Missing test fixtures calling `tripAt`:** making the new `NetworkBuffers` array required without a `?.` fallback breaks two synthetic fixtures that cast `as unknown as NetworkBuffers` without `lineCars` and call `tripAt`: [networkEval.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.test.ts#L505-L508) (called at L568, L576) and [curvedTerminus.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/curvedTerminus.test.ts#L214-L219). Add explicit vehicle records to both, add `curvedTerminus.test.ts` to Production files, and run `npm run test:ts --prefix trainworld/app src/map/curvedTerminus.test.ts` in Done when.
   - **Mixed game check fixture:** [T-8204-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8204-plan.md#L29) asks for one mixed game run without naming a save/scene fixture (from `checks/player-saves.json` or `docs/test-scenes.md`) or including "if it doesn't reproduce in 2 runs, stop and report the shape you need".
   - **Verified ok:** all other readers of `lineCars`, `lineCapacity`, `trainsDrawn`, `carsOf`, `vehicleLengthM`, `drawnCars`, and the sentinel constants are accounted for (`cameraFollow.ts:34` passes `NetworkBuffers` to `trainsDrawn` unchanged); all Done when commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L207-L211) and match [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L17) / [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L5); both tests extend existing tests ([networkEval.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.test.ts#L244-L278) citing `docs/track-and-service.md "Trains on a running line"`, and [tram_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tram_tests.rs#L73-L85)), adding 0 unmapped track tests. (Minor doc note: [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L3695) still names `BOAT_CAR`.)

**Audit coverage ([mode-inferred-audit.md](file:///C:/Users/anita/projects/maps/trainworld/notes/mode-inferred-audit.md)):** Nothing for drawing or sound is missed. All drawing/sound/chart/tooltip inference places (2 and 4–9) are covered; places 1, 3, and 10 belong to T-8203 and T-8205.

## Goals

- No goal tag on `T-8204` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L239-L241).
- goals: none further away

CHECK: PASS WITH FIXES
