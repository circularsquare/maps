VERDICT: simplest
1. Landing A fixes quad shear at the single place quads are built (`STROKE_VS` in [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L515-L535)) via one GLSL helper. Landing B removes ribbon-membership width narrowing and sets `BAND_SHARE = LINE_K + 0.12` so pitch = line width + gap ([bandConstants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.ts#L10-L41)).

2. edit time ok
A is per-vertex shader math only; no edit path or cache is touched. B changes constants and drops shader terms with no whole-world scan; wider pitch can merge more tracks per walk (capped at 127 bends at [bandConstants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.ts#L238)), gated by a stop rule and one `edit_bench` NYC run against master in the same run.

3. derived state: none
A is pure vertex math; B removes derived width-ramp state (`rampStart`, `bandWidth`, `pairExtra`, `u_band_gap`) and reduces `widthLoss` to a 0/1 membership flag (`shared`).

4. visible: Landing A is as asked; Landing B intentionally widens bundles (~1.7x, flagged for Anita's yes), and unintentionally removes the casing gap between adjacent bands in Traffic view.
In Traffic view, `placesOf` packs bands edge-to-edge with no pitch gap ([trafficBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trafficBands.ts#L122-L128)), relying on `u_band_gap` at [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L324-L326) (tested by [bandConstants.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.test.ts#L298-L304)). Deleting `u_band_gap` contradicts the plan's claim that Traffic view is unchanged.

4b. limits: ok for A; B removes `BAND_GAP_PX = 1` ([bandConstants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.ts#L37)), T-6176's `pairExtra` checks ([strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L150-L169)), and unmentioned T-6164's two-band ink-weight test (`ink <= 1.15`, [bandConstants.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.test.ts#L281-L284)), which held up constant-ink bundles and directly conflicts with full-width bundles.
No fixed speed/memory stop rule (`edit_bench` compares with master in the same run). No track-rule row is added or rewritten (R39's 28-word text at [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L178) is unchanged; only its Code column drops `bandWidth`).

5. gaps:
- **Landing A (next build):** Overwriting `len` with the shifted `drawnLen` in `STROKE_VS` also feeds `partSel`'s `toLocal = length(a_seg.zw - a_seg.xy) / len` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L540)) and `v_along = a_full.y * len / max(length(...), 1e-9) + ua` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L546)), distorting `lane_off` conversion and dash phase on steeply swapped segments. Keep `trackLen` for `toLocal` and `a_full.y`'s scale while using `drawnLen` for `ua`, `denom`, and `v_cap`.
- **Landing B (before launch after Anita's yes):**
  - **Traffic-view gap:** Keep the casing-gap carve for `c.tBand` (or add the gap in [trafficBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trafficBands.ts#L122-L128)) so Traffic bands stay separated.
  - **Missed readers of deleted/changed symbols:**
    - `u_band_gap`: [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L437) (`strokeU` uniform list).
    - `bandGap` flag: [perfFlags.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/perfFlags.ts#L65) and [perfFlags.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/perfFlags.ts#L80).
    - `lineShiftPx` (drops `pairEdgePx`): [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1609) (`TRAIN_VS`), [networkEval.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.ts#L351), [drawnJoins.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.test.ts#L28), [bandConstants.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.test.ts#L177-L294), [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L1068-L1097).
    - `pairEdge`: [strokeWidth.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.ts#L69) (`ViewParityField`, `VIEW_DIFFERENCES` at `:85`, `:91`) and [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L51-L70) / `:903`.
    - `SOLO_CONTACT` divides by `rampStart(1)` at [bandConstants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.ts#L63); must drop `rampStart(1)` when `rampStart` is deleted.
    - `a_ramp` and `BAND_WIDTH_GLSL` in [oneWayMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/oneWayMarks.ts#L11), `:414`, `:428`, `:455`, `:611` (`a_ramp` becomes dead once `bandWidth` goes).
  - **Missed breaking tests:** [bandConstants.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.test.ts#L281-L284) (T-6164 ink weight), `:202-207` (verbatim `lineShiftPx` call strings), and [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L125-L137) (`widthRamp` gradual-narrowing check).

6. T-7254 has no goal tag on its head line ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L802)); for the goals the plan cites ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L28-L30)):
- goal L1: true after this plan (A removes slope-dependent thinning; B makes width constant in and out of bundles).
- goal L3: true after this plan (B spreads lines only as far as full-width bands need to avoid overlap).
- goals: none further away (no new refusal, rollback, or regression on T1-T9, L1-L4, P1-P3, D1-D5).

CHECK: PASS WITH FIXES
