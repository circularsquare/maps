1.
VERDICT: simplest
Splitting only `STROKE_VS` and `STROKE_FS` (plus their stroke-only constants) into one new file (`strokeShaders.ts`) instead of three, and dropping the `stopMarkers.ts` split (currently 1,653 lines in [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1645-L1653), 347 under the 2,000-line gate in [line-limit.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/line-limit.mjs#L12)), is the smallest cut that gives [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1-L1999) (1,999 lines) headroom, with no re-exports or parallel path kept.
rule: none (internal file split, no player-facing rule); exceptions: none

2. edit time ok
Static GLSL template strings move between two ES modules with zero runtime, sim, or edit-path changes.

3. derived state: none
No new cache, table, or duplicated constant; `rendererShaders.ts` remains the single owner of shared constants and GLSL helpers, with no re-exports.

4. visible: as asked
Pure internal cleanup; no player-visible change, strings, or changelog entry.

5. limits: ok
No fixed speed/memory stop rule, no removed penalty/rule/test limit, and no track rule changes.

6. gaps: minor symbol/command omissions in Steps 1–2 and test command spelling (no missed readers, no behaviour change):
   - **Step 1 misses `HOT_LINE_MIX`** ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L60)): used only inside `TOUCHED_GLSL` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L148)). Move `HOT_LINE_MIX` into `strokeShaders.ts` alongside `TOUCHED_GLSL` (leaving the station-rim half of its comment at `:58-59` with `HOT_RIM_MIX`/`HOT_STATIONS`).
   - **Step 2 misses `CROWD_LOAD_FROM` and `CROWD_LOAD_STRONG`** ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L155)), both interpolated in `STROKE_VS` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L496)), from the shared imports from `rendererShaders.ts`. (`strokeShaders.ts` will also keep shared imports from `./gl`, `./linePlace`, `./visibility`'s `LEVEL_SHOWN_GLSL`, and `../game/types`'s `LEVEL_MAX`, while `rendererShaders.ts` keeps `CABIN_BELOW` from `./networkTypes`.)
   - **Test command spelling**: [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210) requires the `.test.ts` suffix (`npm run test:ts --prefix trainworld/app src/map/<file>.test.ts`, one file per call).
   - **Verified ok**: `git grep` confirms the only importers of `STROKE_VS`/`STROKE_FS` are [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L47), [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L11) (labels at [L1085-L1086](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L1085-L1086)), and [bandConstants.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.test.ts#L6); none of the moved private helpers are exported; [shader-varyings.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/shader-varyings.mjs#L31-L46) discovers shader modules dynamically via `renderer.ts` imports; doc references match [code-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/code-map.md#L279) and [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L247-L248) (`FULL_FLOOR` etc. at [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L341-L342) stay in `rendererShaders.ts`); no cycle is introduced; verification fits the App logic budget in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119).

## Goals

- No goal id in `T-8356`'s head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L478-L479)).
- goals: none further away (checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)).

CHECK: PASS WITH FIXES
