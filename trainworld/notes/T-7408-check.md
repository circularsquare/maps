1.
VERDICT: simplest
- Unifying all six `BAND_ATTRS` entries to normalized signed 16-bit floats removes `normalized`, the `vertexAttribIPointer` branch in [strokeGather.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeGather.ts#L10-L19), and `curveShift`'s float-to-`ivec4` repacking in [bandConstants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.ts#L368-L372).
- Replacing `struct StrokeCtx` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L298-L302)) with file-scope variables set in `main()` matches `g_run` in `TRAIN_VS` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1556)) and deletes the 33-arg constructor and test copy. No second model or device-specific branch is kept.

2. edit time ok
- Keeps the same `Int16Array` and 44-byte stride (`BAND_STRIDE = 22`, [bandConstants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.ts#L80)), O(1) `startOf`/`setStart` bit ops, and `StrokeGather` copy path ([strokeGather.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeGather.ts#L130-L165)); no new scans or per-edit work.

3. derived state: none
- No cache, table, or synced copy is added; band buffers are runtime-only (not saved), and the GLSL file-scope variables are per-vertex values written once in `main()`.

4. visible: as asked
- No UI, text, settings, or intended visual change on working GPUs; the two "Not asked for" items in [T-7408-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7408-plan.md#L100-L102) are questions for Anita, not changes in this landing.

5. limits: ok
- All stop rules in [T-7408-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7408-plan.md#L57-L60) compare against master in the same run (no fixed speed or memory numbers). No penalty, rule, refusal, or test limit is removed; 0 track rule rows added or rewritten.

6. gaps:
- **Refused test commands on worker allowlist:** [T-7408-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7408-plan.md#L127) instructs `npx vite-node src/map/bandConstants.test.ts` (and `linePlace.test.ts`, `strokeWidth.test.ts`) from `trainworld/app`, which is refused by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L205-L208) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L843-L844) (`npx` only allows `tsc --noEmit`). Change to `npm run test:ts --prefix trainworld/app src/map/bandConstants.test.ts` (and the same for `linePlace.test.ts` and `strokeWidth.test.ts`). The other two commands (`npm run check --prefix trainworld/app` and `node trainworld/checks/gates.mjs --change fix`) are allowed ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L302), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L841)).
- **Missed test-harness readers of `main()` locals losing types:** Removing type prefixes in `main()` for file-scope variables ([T-7408-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7408-plan.md#L50)) also affects the source slices in [bandConstants.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.test.ts#L347-L349) (`STROKE_VS.indexOf("  bool trafficLine")`) and [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L40) (`STROKE_VS.indexOf("  bool bpLine")`), and [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L107) / [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L180) / [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L1053-L1054) if `main()` calls the new decoder/joiner on `a_start`/`a_end`/`a_start_ref`/`a_end_ref`. Also ensure file-scope declarations of `trafficLine`/`trafficBand`/`tBand` sit **above** `StrokeEnd strokeEnd(` so the `// view:` source tag check at [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L1006-L1008) does not flag them.
- All other readers (`BAND_ATTRS`, `bindBands`, `startOf`/`setStart`, `bandEnd`, `curveShift`, `placeAt`, `StrokeCtx`, `strokeEnd`), fixtures (`t3302-tokyo-day77.save`, `T-007-real-nyc.save`), `?published=1` behavior ([lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L21)), and App-logic budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L186)) check out against master.

## Goals
- T-7408 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L466-L469)) carries no `{goal:...}` tag.
- goals: none further away

CHECK: PASS WITH FIXES
