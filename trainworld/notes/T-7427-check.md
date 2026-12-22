VERDICT: simplest

1. Single helper `placeZoom(zoom, size)` reads the existing size-1 table at the equivalent zoom with no per-size table, layout pass, or texture; planned lines reuse the built path via `bpLine`. Old code stays behind `?places=1` (off) and the plan names `T-7302` to delete it ([T-7427-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7427-plan.md#L49-L59)).

2. edit time ok
   - One small fixed-point sum per frame in `strokeUniforms`; no edit/preview work, no whole-world scan, no skipped cache.

3. derived state: none
   - `rnd.placeZoom` is already overwritten every frame in [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L205-L206). For [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L260), `this.bandPx / pxPerUnitAt(zoom)` is already `this.bandShiftM * kAtY(0)` ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L185)), so no second zoom field is needed.

4. visible: as asked
   - Switch off changes nothing. With `?places=1`, line sizes and normal-width planned lines match `T-7427` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L524-L526)) and `a-2026-12-16-17`; blue edges outside planned lines stay under "Not asked for".

5. limits: ok
   - No fixed speed/memory stop rules, no removed penalties, rules or test limits, 0 track-rule rows added/rewritten.

6. gaps:
   - **`STROKE_VS` `lt` misses planned tram lines with places:** [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L463) sets `lt = (blueprint && !placement) || ghost ? u_lanes.w : u_width.z * tw;` directly instead of checking `bpShape` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L445)). Changing only `bpLine` on line 430 leaves a planned tram line (`tw = 0.75`) at rail width once tracks part (`t > 0`). **Fix:** change line 463 to `bpShape ? u_lanes.w : u_width.z * tw;` and cover tram in the new `strokeWidth.test.ts` planned-vs-built parity check.
   - **`pick.ts` planned `growth` is not zero with places:** [T-7427-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7427-plan.md#L45-L47) says `pick.ts` is old-shift-only and needs no edit. On master (now post-T-7425), [pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L222-L225) still reads `d0`/`d1` (`readRailOff`) when `place` is set and forces `growth = 1` for `F_BLUEPRINT`, whereas [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L358) uses `lineGrowth(G, loneW)` whenever `builtLine` is true. **Fix:** guard `pick.ts:222` with `!place && (flags & F_BLUEPRINT) !== 0` and add `pick.ts` to Production files.
   - **Notes (non-blocking):** `T-7425` has now landed on master, so `after:T-7425` is already met. All listed commands (`npm run test:ts --prefix trainworld/app -- src/map/...`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change feature`) match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L205-L208) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L290-L303); running the full suite with `?places=1` on is intentionally deferred to `T-7376` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L512-L514)).

## Goals

- goal L3 still untrue: everything stays behind `?places=1` (off), and Traffic view, remaining layout overlaps, full-suite pass, incremental layout and switch-on are still open; held by T-7433, T-7375, T-7376, T-7399 and T-7302 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L31), [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L508-L531)).
- goals: none further away

CHECK: PASS WITH FIXES
