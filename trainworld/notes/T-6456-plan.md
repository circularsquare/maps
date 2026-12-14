# T-6456 plan: one GLSL rule and uniform setter for track display-mode colours (drawing finding 7)

Written against master `13489b6d8` (2026-12-13); revised after Opus check (`artifacts/trainworld/claude-reviews/T-6456-check.md`). Paths under `trainworld/`.

## Simplest model and invariant
- **Invariant:** One GLSL definition in `rendererShaders.ts` owns every track display-mode leaf colour function (`levelRgb`, `speedRgb`, `bpFadeRgb`, alongside `profitRgb`/`profitAt` and `directionRgb`), and one `setTrackPaint` helper with one `TRACK_PAINT_UNIFORMS` list owns the shared uniform upload for both track strokes and track chevrons.
- **Why nothing simpler works:**
  - Folding only GLSL leaves the 10 shared uniforms uploaded in two places with mismatched mode names (`u_paint` in `rendererDraw.ts` vs `u_mode` in `oneWayMarks.ts`), so adding a display mode or palette uniform still edits both uploaders and both uniform tables.
  - Folding only the uniform setter leaves the speed ramp, level ramp (3 copies) and blueprint lightening (`0.8` toward `u_bp_off_fade` / `0.45` toward white, 5 copies) repeated across shaders.
  - A shared `trackModeRgb` dispatcher is unnecessary because `STROKE_VS` mixes stroke-only rules (ghost, casing, bad-track flag, `u_kind == 2`, placement exclusions, per-fragment `profitParted`, two-colour Direction split `v_color_l`) into its dispatch; sharing the leaf functions keeps both shaders clear and minimal.

## Changes
- **`app/src/map/rendererShaders.ts`:**
  - Export `LEVEL_RGB_GLSL` (`vec3 levelRgb(float lv)`), `BP_FADE_GLSL` (`vec3 bpFadeRgb(vec3 c, bool swOff)`), and `TRACK_PAINT_GLSL` (combining `LEVEL_RGB_GLSL`, `DIRECTION_GLSL`, `PROFIT_GLSL`, `BP_FADE_GLSL`, and `vec3 speedRgb(float v)`). None of `LEVEL_RGB_GLSL`, `SPEED_RGB_GLSL`, or `BP_FADE_GLSL` declare uniforms; each goes after the host shader's uniform declarations (`DIRECTION_GLSL` keeps its own `u_heading`).
  - Have `TOUCHED_GLSL` call `bpFadeRgb(c, swOff)` when `lighter` is true.
  - Export `TRACK_PAINT_UNIFORMS` (`u_paint`, `u_level_colours`, `u_heading`, `u_casing_rgb`, `u_profit`, `u_profit_n`, `u_track`, `u_bp_off_rail`, `u_bp_off_fade`, `u_level_hide`), `TrackPaint` interface, and `setTrackPaint(gl, u, paint)` (binds `profitTex` on `TEXTURE12`, restores `TEXTURE0`, resolves `mode === 3 && !profitTex ? 0 : mode` once).
  - In `STROKE_VS`: replace `${DIRECTION_GLSL}`, `${TOUCHED_GLSL}`, `${PROFIT_GLSL}` with `${TRACK_PAINT_GLSL}` then `${TOUCHED_GLSL}` (so `bpFadeRgb` precedes `touchedRgb` and nothing is defined twice); call `levelRgb(...)` and `speedRgb(a_speed)`.
  - In `STROKE_FS`: include `${BP_FADE_GLSL}` before `${TOUCHED_GLSL}`.
- **`app/src/map/oneWayMarks.ts`:**
  - In `VS`: rename `u_mode` to `u_paint`; replace `${DIRECTION_GLSL}` and `${PROFIT_GLSL}` with `${TRACK_PAINT_GLSL}`; keep a 4-line `if/else` calling `directionRgb`, `levelRgb`, `speedRgb`, `profitRgb(profitAt(..., a_along))` and one `if (bp) col = bpFadeRgb(col, swOff)` for modes 1-4 (mode 0 stays `swOff ? u_bp_off_rail : bp ? u_bp_rgb : u_track`).
  - Narrow `TrackChevronStyle` to `{ paint: TrackPaint; bpRgb: Float32List; darken: number; apartPx: number }`.
  - In `OneWayChevrons.init`: spread `...TRACK_PAINT_UNIFORMS` in `uniforms(...)`.
  - In `OneWayChevrons.draw`: call `setTrackPaint(gl, u, tr.paint)` when `tr` is set; in the `else` branch (loop chevrons), zero `u_paint`, `u_profit_n`, `u_darken`, `u_apart`, `u_level_hide` as before.
- **`app/src/map/gradeMarks.ts`:**
  - Include `${LEVEL_RGB_GLSL}` in `FS` after its uniform declarations and replace the inline `M_RAMPEND` level blend with `levelRgb(v_s.y)`.
- **`app/src/map/renderer.ts`:**
  - In `NetworkRenderer.init`: spread `...TRACK_PAINT_UNIFORMS` into `this.strokeU`.
- **`app/src/map/rendererDraw.ts`:**
  - In `strokeUniforms`: construct `paint: TrackPaint` once, call `setTrackPaint(gl, u, paint)`, and return `paint` on `Ctx2` (flowing into `Ctx3`).
  - In `trackChevronStyle`: reuse `c.paint` (or `{ ...c.paint, mode }` when `mode !== c.paint.mode`), keeping `darken` outside `TrackPaint` since it depends on the passed `mode`.

## Readers, from a search
- **`PROFIT_GLSL`** (owner `rendererShaders.ts:81`, becomes module-private): `rendererShaders.ts:245`, `:601`; `oneWayMarks.ts:15`, `:429` (replaced by `TRACK_PAINT_GLSL`).
- **`rampBlend`** (owner `rendererShaders.ts:70`, becomes module-private): `rendererShaders.ts:76`, `:94`; `oneWayMarks.ts:15`, `:387` (deleted).
- **`DIRECTION_GLSL`** (owner `directionColour.ts:67`, unchanged): `rendererShaders.ts:21`, `:243`; `oneWayMarks.ts:16`, `:428` (now pulled in via `TRACK_PAINT_GLSL`).
- **`u_mode`** (owner `oneWayMarks.ts:402`, renamed `u_paint`): `oneWayMarks.ts:436`, `:485`, `:488`, `:493`, `:498`, `:593`, `:668`.
- **`TrackChevronStyle`** (owner `oneWayMarks.ts:540`): `oneWayMarks.ts:572`; `rendererDraw.ts:446` (`trackChevronStyle`).
- **`STROKE_VS`** (owner `rendererShaders.ts:124`, width/band slice untouched): `renderer.ts:415`; `strokeWidth.test.ts:30-40`; `bandConstants.test.ts:30`, `:180-182`.
- **`u_level_colours` / `u_bp_off_fade` / `u_bp_off_rail` / `u_track` / `u_heading` / `u_casing_rgb`** (shared paint uniforms, owner `setTrackPaint`): `renderer.ts:430`; `rendererDraw.ts:149-153`, `:173-179`, `:202-203`; `oneWayMarks.ts:593`, `:668-684`; `gradeMarks.ts:116`, `:155`, `:327` (keeps its own `u_level_colours` upload, shares `LEVEL_RGB_GLSL`).

## Deletes
- `oneWayMarks.ts`: `SPEED_BLEND_CHEV`, the 4 repeated blueprint-mix lines, the inline level-ramp math in `VS`, the 10 repeated uniform fields on `TrackChevronStyle`, and their 10 individual `gl.uniform*` uploads in `OneWayChevrons.draw`.
- `rendererShaders.ts`: `SPEED_BLEND` constant, `export` on `rampBlend` and `PROFIT_GLSL`, inline level-ramp math in `STROKE_VS`, separate `${DIRECTION_GLSL}` and `${PROFIT_GLSL}` lines in `STROKE_VS`.
- `gradeMarks.ts`: inline level-ramp math in `M_RAMPEND`.
- `rendererDraw.ts`: 10 individual track-paint `gl.uniform*` calls in `strokeUniforms`, and duplicate `headingTable`/`rgbf` construction in `trackChevronStyle`.

## What the player will see
Nothing. Pure internal refactor: track strokes, one-way track chevrons, and ramp-end marks produce identical colours in every display mode (Line, Level, Speed, Profit, Direction) and in both light and dark themes. No player text changes and no changelog item.

## Edit time and derived state
- **Edit time:** Slightly better (eliminates duplicate `headingTable`/`rgbf` allocations per stroke redraw when track chevrons are visible); zero new loops or scans.
- **Derived state:** None.

## Production files
- `trainworld/app/src/map/rendererShaders.ts#LEVEL_RGB_GLSL#BP_FADE_GLSL#TRACK_PAINT_GLSL#TOUCHED_GLSL#TRACK_PAINT_UNIFORMS#TrackPaint#setTrackPaint#STROKE_VS#STROKE_FS`
- `trainworld/app/src/map/oneWayMarks.ts#VS#TrackChevronStyle#OneWayChevrons`
- `trainworld/app/src/map/gradeMarks.ts#FS`
- `trainworld/app/src/map/renderer.ts#NetworkRenderer`
- `trainworld/app/src/map/rendererDraw.ts#strokeUniforms#trackChevronStyle`

## Done command, fixture, budget
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/map/strokeWidth.test.ts`
- `npm run test:ts --prefix trainworld/app src/map/bandConstants.test.ts`
- Screenshot + warning check on the real NYC save (`T-007-real-nyc.save`) at chevron zoom across display modes (Level, Speed, Profit, Direction), compared against master (expecting 0 pixel diff and zero `"not drawn"` console warnings from `compileOptional`), saved to `artifacts/trainworld/review/T-6456-*.png`.
- `node trainworld/checks/gates.mjs --change refactor`
- **Stop rule:** Any WebGL shader compile error, `"not drawn"` console warning, non-zero pixel diff vs master in any display mode, or failure in `strokeWidth.test.ts`/`bandConstants.test.ts` stops the build.
- **Budget:** Typecheck + 2 unit tests + colour screenshots vs master (no benchmarks).

## Estimate
- **Similar work:** Small 5-file map tidy removing ~60 production lines, no Rust/WASM rebuild needed.
- **Estimate:** **35-45 min** (Gemini Neon).

VERDICT: simplest
