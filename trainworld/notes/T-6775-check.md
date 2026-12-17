VERDICT: simplest
Reuses one free bit (`0x40`) in the existing per-frame stencil buffer (`[rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L622-L625)`, `[rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L800-L851)`) with a 3-step `u_step` split in `PLATFORM_FS` (`[rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1183-L1236)`) to avoid the 1 px AA seam and preserve chevrons (the `cov * (markA - a) / (1 - a)` blend algebra is exact for premultiplied `ONE, ONE_MINUS_SRC_ALPHA`), plus moving `fill-opacity` to group `opacity` on `.ghost-platforms` (`[style-screens.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-screens.css#L461-L462)`). No extra FBO, geometry union, or stored state.

2. edit time ok
Pure rendering change (`[rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts)`, `[renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts)`, `[rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts)`, `[style-screens.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-screens.css)`). Zero work on edit, trial, or preview; two extra instanced draw calls over already-gathered strip VAOs per station pass when `zoom > 14.5`.

3. derived state: none
`PLATFORM_BIT` lives only in the WebGL stencil buffer, cleared every frame at `[rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L624)` and cleared per selected station by pass 1's white mark at `[rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L906-L909)`.

4. visible: as asked
Overlapping platforms (and the placement ghost's own overlapping strips) draw as one flat grey instead of darkening; lone strips, chevrons, and track through stations are unchanged, with no new controls or player text (`[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L828-L830)`).

4b. limits: ok
Stop rule checks pixel equality within one screenshot (overlap vs. lone strip) and track visibility through strips; no fixed speed/memory threshold, and no penalty, rule, or test limit is removed.

5. gaps: one shader-binding fix in `drawPlatforms` (`[rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L803-L850)`): the wedge loop binds `rnd.wedgeFillProg` (`[rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L839)`), so `strips(step)` (or the call before `strips(1)`) must re-bind `gl.useProgram(rnd.platProg)` after the wedge loop when `hasWedges` is true, or `gl.uniform1i(pu.u_step, 1)` will hit `GL_INVALID_OPERATION` and draw with the wrong program. All other readers verified by search (`[buildingFloors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/buildingFloors.ts#L494-L508)`, `[busLayer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busLayer.ts#L960-L977)`, `[shadeLayer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/shadeLayer.ts#L149-L159)`, `[strokeCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeCache.ts#L143-L152)`, `[stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L551-L619)`), done command and T-6770 scene fixture (`[T-6770.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6770.md#L12-L20)`) match, no mode/option starting off, and no edit pricing touched.

6. goals: none further away
T-6775 carries no goal tag in `[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L828)`. Checked against all goals in `[GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L43)`: rendering-only change with 0 track rules added or removed, track through stations preserved via the updated `through` stencil mask (`[rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L932-L934)`), and no edit/load performance impact.

CHECK: PASS WITH FIXES
