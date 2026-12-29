# T-6456, finding 1: the schematic runs its math one way (plan, 12-28)

Written by Neon from the code on master 12-28, worked in by the orchestrator. It replaces the older plan (git has it): findings 3, 4, 6, 7 and 10 are done, 2 is done by T-7731,
5 and 9 are not worth doing, 8 is folded when someone is in those files anyway (about 20 lines).

**Why.** The schematic keeps two copies of its math: one in Rust, which every player runs, and one in TypeScript, used only when WASM fails to load or a grid is tiny. The app cannot
run without WASM at all, so the second copy guards nothing and every fix has to be made twice. About 1,400 lines go. Nothing a player sees changes.

**Stop and report** if a small grid (under 4,096 cells) draws differently after step 4 or 6: say where, with both pictures.
**Load the WASM once**: a second copy of the module in the worker is fine only if master already has it; say which.

### Plan for Finding 1 (app-only, ~1,400 lines removed)
1. **Single WASM accessor (`app/src/diagram/carryWasm.ts`):** Replace the 7 wrapper factories and `typeof` probes with `loadDiagramWasm()` (cached `import("../wasm/track/sim")` + `await w.default()`) and `diagramWasm()` returning the loaded module (throwing if uninitialized). Drop the `skeleton_wasm` wrapper (Rust `thin_pass` calls it internally; no Rust edit).
2. **`app/src/workers/diagram.worker.ts`:** Await `loadDiagramWasm()` at the start of `onSheet`; remove `carryJs`, all 7 `set*` calls, and the `catch -> return null` JS fallback (let a WASM load failure surface through the worker's error path).
3. **`app/src/diagram/sheetLines.ts`:** Delete `jsCarrySolver`, `setCarrySolver`, `setGridWasm`, `GridWasm`, `mulEdge`..`pcg9`, and all 6 `else` JS branches in `sheetMap`; call `diagramWasm()` directly (`CarrySolver`, `rasterize_grid_u8/u16`, `past_edge_fill_u8/u16`, `majority_clean_u8/u16`, `drop_small_u8/u16`, `extract_coast_edges_u8/u16`, `extract_border_edges_u8/u16`).
4. **`app/src/diagram/sheetThin.ts`:** Delete `setThinWasm`, `ThinWasm`, `N >= 4096` guards, JS `thinPass`, JS `smoothEdges`, `skeleton`, `chainsOf`, `classMask`, `GUARD`, `SIDES`, and unused `fitOcti`/`chamfer` imports; call `diagramWasm().thin_pass_u8/u16` and `smooth_edges_u8/u16` directly. Keep `fillZones`, `isZone`, `rejoinWater`.
5. **`app/src/diagram/sheet.ts`:** Delete `setSheetWasm`, `SheetWasm`, `SheetProbWasm`, `mulBsr`, `invDiag`, `gs`, `ROWS`, `RP`, `RQ`, `gram`, `GA`, `GS`, `restRows`, and JS bodies of `bound`, `galerkin`, `vcycle`, `pcg`, `tighten`, `assemble` (plus `Prob.bufs`, `Prob.dense`, `Prob.rhs`, `loc`/`lb`/`rR`/`rGa`/`rGs`); call `diagramWasm().bound_field_wasm` and `new (diagramWasm().SheetProbSolver)(...)` directly.
6. **`app/src/diagram/waterReal.ts`, `lsqr.ts`, `layout.ts`:** Delete `setChamferSolver` + `w * h >= 4096` + JS `chamfer`; delete `setLsqrSolver`, `norm`, JS `lsqr`; delete `setSepSolver`, `hild`, `project`, and JS `settle` loop. Call `diagramWasm().chamfer_wasm`, `lsqr_solve`, and `SepSolver` directly.
7. **Switch & docs:** Remove `perfOff("carryWasm")` from `app/src/diagram/view.ts:814` and `"carryWasm"` from `app/src/perfFlags.ts:16,22`; update `docs/ui-diagram.md:534` and `docs/code-tour.md:135`.
8. **Files:** `app/src/diagram/{carryWasm,sheetLines,sheetThin,sheet,waterReal,lsqr,layout,view}.ts`, `app/src/workers/diagram.worker.ts`, `app/src/perfFlags.ts`, `docs/{ui-diagram,code-tour}.md`.
9. **How to check:** `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/diagram/graph.test.ts`, `node trainworld/checks/gates.mjs --change delete`, plus one `play.mjs` run opening the schematic with water on (NYC save + a small save with `< 4,096`-cell grids) compared against master screenshots and zero console errors.


## Production files
- trainworld/app/src/diagram/carryWasm.ts#*
- trainworld/app/src/diagram/sheetLines.ts#*
- trainworld/app/src/diagram/sheetThin.ts#*
- trainworld/app/src/diagram/sheet.ts#*
- trainworld/app/src/diagram/waterReal.ts#*
- trainworld/app/src/diagram/lsqr.ts#*
- trainworld/app/src/diagram/layout.ts#*
- trainworld/app/src/diagram/view.ts#*
- trainworld/app/src/workers/diagram.worker.ts#*
- trainworld/app/src/perfFlags.ts#*
- trainworld/docs/ui-diagram.md
- trainworld/docs/code-tour.md

VERDICT: simplest
