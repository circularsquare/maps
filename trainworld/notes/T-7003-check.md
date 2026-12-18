VERDICT: simplest
The runtime change is one factor on the existing `v_wire_hw` assignment in `STROKE_VS` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L603-L605)), reusing `lfm` and `t` (`u_lanes.y`) which are already in scope ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L356)). `STROKE_FS` already fades sub-pixel `v_wire_hw` smoothly to `0` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L703-L706)), and both Line (`lm == 0`) and Traffic (`lm == 1`, `lm == 2` for `lfm <= 0`) share the same branch.

2. edit time ok
Render-only vertex shader multiply; no sim, save-load, or per-edit work.

3. derived state: none
Reads existing `u_lanes.y` ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L223), [rendererParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererParts.ts#L100-L106)) and `a_lane` (`lfm`).

4. visible: as asked
Zoomed out (`t == 0`) is unchanged; zoomed in (`t` 0→1 as double track parts, ~z16.3–z16.8 at Leeds), single-track high speed lines and per-track rows (`lfm <= 0`, Line and Traffic, built and planned) fade their white stripe smoothly to a plain solid line; double track (`lfm > 0`) is unchanged.

4b. limits: ok
No fixed speed/memory stop rules, no penalties or test limits removed (only the single-track expectations at [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L162) and [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L232) update to match her rule), and 0 track rule rows added or rewritten.

5. gaps: two minor fixes in the plan's command and GLSL snippet
- **Done command ([T-7003-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7003-plan.md#L97-L98)):** `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts src/map/bandConstants.test.ts` passes two files to `vite-node` ([package.json](file:///C:/Users/anita/projects/maps/trainworld/app/package.json#L15)), which only executes the first file and is refused by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L205) (single `src/.../*.test.ts` per call). Split into two `npm run test:ts` commands.
- **GLSL float literals ([T-7003-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7003-plan.md#L41)):** write `(lfm > 0.0 ? 1.0 : 1.0 - t)` rather than `(lfm > 0 ? 1 : 1 - t)` — `STROKE_VS` is GLSL ES 300 where `int`/`float` mismatches fail WebGL compilation (and `strokeWidth.test.ts`'s JS eval would not catch it).
- **Verified ok:** `HSR_WHITE_SHARE`, `u_lanes`/`laneState`, and `lfm` readers all match the plan's Readers table (`git grep`); `c795` is at [next.json](file:///C:/Users/anita/projects/maps/trainworld/changelog/next.json#L79-L89) and the `ui-map.md` line at [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L251); no other tests in `strokeWidth.test.ts` or `bandConstants.test.ts` break; the Leeds save and `sweep_leeds.js` exist; no off-by-default setting or edit-pricing path is touched.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L737) carries no `{goal:...}` tag for T-7003. None of the goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) are made less true (L1 line widths `w`/`cw` are untouched; no track rules, placement, or refusals are changed).

CHECK: PASS WITH FIXES
