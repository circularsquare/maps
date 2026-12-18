VERDICT: simplest
- One width/spread owner ([strokeWidth.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.ts)) with GLSL twins, one CPU view helper (`viewStrokeSetup` in [rendererParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererParts.ts)), and one `VIEW_DIFFERENCES` table enforced by both a numeric parity loop and a source tag check.
- Replaces duplicated per-view branches (`paired`, `ramping`, `!trafficLine` in `builtLine`/`tk`, Traffic modes 2–3, `narrowest`, `foldWidth`) and folds T-6592 L2 in as L1.

2. edit time ok
- Render-only change (vertex shader math and O(1) per-frame uniform setup); no edit-time, whole-save, or buffer-rebuild work.
- Keying `linesApart` on `bareApart` ([rendererDraw.ts:229,321](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L229)) runs the under/over split earlier (~z12) without adding draw calls (each pass skips the other phase's modes).

3. derived state: none
- Spread, width, and `viewStrokeSetup` are pure functions of zoom, 4 m on screen, flags, and `a_wmul`; `bandFold`/`bandStrength` drop `narrowest` and now match [drawnJoins.ts:18,26](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L18-L26).

4. visible: pale band close in waits on Anita (plan's open question), and unifying `bandFold` shifts ribbon unfolding later when a line is selected or boxes are in view (z15.7–16.5 vs z14.9–15.7) and lets muted ribbon lines sit up to ~1.5 px off their rails briefly at z16–16.7 (flagged in plan's "Not asked for").
- Trains sticking out up to 2 px in L1 was already approved by Anita on 12-18 ([T-6592-plan.md:132](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6592-plan.md#L132)).

4b. limits: ok
- No fixed speed or memory stop rules. No penalties or test limits removed; only Traffic's old per-track mode expectations in [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts) are updated to the unified rule.

5. gaps: three concrete L2 bugs if the Traffic pale band is kept, plus minor reader/test-caller omissions:
- **`LINE_GAP` cuts a hole in the pale band (`lm == 1`):** [rendererShaders.ts:473,597-600](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L597-L600) sets `innerGap` and `v_stroke_flags |= LINE_GAP` whenever `builtLine && lfm > 0.0`, without checking `lm == 0`. Today `builtLine` excludes `trafficLine` so it never runs in `lm == 1`; once L2 drops `!trafficLine` and draws `[1, 0]`, `lm == 1` must be excluded from `LINE_GAP` / `innerGap`.
- **Pale band pops in solid over quiet Traffic lines at z16.7:** With `LINE_GAP` active in `lm == 0`, a quiet Traffic line (e.g. 2.8 px wide) opens a see-through gap at z15.3 (`G > 2.8 px`), up to 4.2 px wide by z16.69. At z16.70 (`lanes.t = 0+`), `laneModes` turns on `lm == 1` with `mix(v_color, u_casing_rgb, 0.6 * t)` ([rendererShaders.ts:622](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L622)), which is full solid colour at `t = 0+` — abruptly filling the open gap before fading pale. If the band is kept, its fade-in needs to start from transparent or align with parting so quiet lines don't pop.
- **Double casing / crowded red dashes on Traffic `[1, 0]`:** [rendererDraw.ts:279](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L279) only skips `cas > 0 || full` when `look === "band" && mode > 1`. With Traffic lines using a new look returning `[1, 0]` once apart, neither mode is `> 1` and `look !== "band"`, so both `mode === 1` and `mode === 0` will draw casing and crowded (`u_full_pass` 1/2) passes unless filtered.
- **Test callers & readers table:** L2's test expectations note misses `strokeWidth.test.ts:157` (hardcodes `mode = 2` for Traffic), `:210` (`hsrCases` passes `"band"` for Traffic), and `:456` (`pairViews` passes `"band"` for Traffic). Readers table also omits [strokeWidth.test.ts:172](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L172) (`lineWidthPx`), [rendererDraw.ts:224](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L224) (`narrowest` return), and `trafficBands` pick/train readers ([renderer.ts:234-250,580-581](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L234-L250), [rendererTrains.ts:137,208](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererTrains.ts#L137)).
- Done command, fixture, and zoom sweep are complete; no new off-by-default setting or edit-pricing step.

6. goal L1 still untrue: a line's width still varies inside station boxes (box cap), on planned stretches (blueprint middle), during the half-zoom growth window before tracks part, and by riders in Traffic view (on purpose); held by nobody (T-6592's open "Not asked for" questions / Traffic riders by design).
goals: none further away
- L2 is helped (GPU `bandFold` now matches [drawnJoins.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts)); L4 trains stay on real rails; no track/station refusals or perf regressions.

CHECK: PASS WITH FIXES
